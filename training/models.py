"""Portable model architectures shared by training and CPU serving."""
import torch
from torch import nn
from .vocabulary import QUALITIES


class ChordMLP(nn.Module):
    def __init__(self,input_size,hidden=96):
        super().__init__();self.body=nn.Sequential(nn.Linear(input_size,hidden),nn.ReLU(),nn.Dropout(.1),nn.Linear(hidden,hidden),nn.ReLU())
        self.root=nn.Linear(hidden,13);self.quality=nn.Linear(hidden,len(QUALITIES))
    def forward(self,x):
        z=self.body(x);return self.root(z),self.quality(z)


def transpose_features(x,root,shifts):
    """Feature-space pitch-class augmentation; never relabel N or masked roots."""
    parts=x.reshape(len(x),-1,2,12)
    indices=(torch.arange(12,device=x.device)[None,:]-shifts[:,None])%12
    moved=parts.gather(-1,indices[:,None,None,:].expand_as(parts)).reshape_as(x)
    pitched=(root>=0)&(root<12)
    return moved,torch.where(pitched,(root+shifts)%12,root)


def root_relative(x,root):
    parts=x.reshape(len(x),-1,2,12)
    root=torch.where((root>=0)&(root<12),root,0)
    indices=(torch.arange(12,device=x.device)[None,:]+root[:,None])%12
    return parts.gather(-1,indices[:,None,None,:].expand_as(parts)).reshape_as(x)


class RootRelativeMLP(nn.Module):
    def __init__(self,input_size,hidden=192,dropout=.15):
        super().__init__()
        def body():return nn.Sequential(nn.Linear(input_size,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,hidden),nn.ReLU())
        self.root_body=body();self.family_body=body()
        self.root=nn.Linear(hidden,13);self.quality=nn.Linear(hidden,len(QUALITIES))
    def forward(self,x,root_targets=None):
        roots=self.root(self.root_body(x))
        # Teacher roots for supervised family learning; predicted roots for every evaluation/inference.
        root=roots.argmax(1) if root_targets is None else root_targets
        qualities=self.quality(self.family_body(root_relative(x,root)))
        return roots,qualities


def make_model(config,input_size=None):
    size=input_size or 24*(2*config['context']+1)
    kind=config['architecture']
    if kind=='context-mlp-v1':
        model=ChordMLP(size,config.get('hidden',96))
        for layer in model.modules():
            if isinstance(layer,nn.Dropout):layer.p=config.get('dropout',.1)
        return model
    if kind=='root-relative-mlp-v2':return RootRelativeMLP(size,config.get('hidden',192),config.get('dropout',.15))
    raise ValueError('Unknown model architecture: '+kind)
