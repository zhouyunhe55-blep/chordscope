"""Early-encoder supervised learning with optional true-performance invariance."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class PairedChordModel(nn.Module):
    def __init__(self,chord_conformer):
        super().__init__();self.encoder=copy.deepcopy(chord_conformer)
        self.encoder.requires_grad_(False)
        for layer in self.encoder.conformer_layers[:2]:layer.requires_grad_(True)
        self.encoder.output_layer.requires_grad_(True)
        self.harmony=nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Linear(96,64))
        self.pitch=nn.Linear(64,12);self.boundary=nn.Linear(256,1)

    def train(self,mode=True):
        super().train(mode)
        for layer in self.encoder.conformer_layers[2:]:layer.eval()
        return self

    def forward(self,cqt):
        if cqt.ndim!=2 or cqt.shape[-1]!=252:raise ValueError('Expected native [time,252] input')
        x=F.pad(cqt,(0,4))[:,None]
        for layer in self.encoder.conformer_layers:x=layer(x,None)
        hidden=x[:,0];harmony=self.harmony(hidden)
        delta=hidden-torch.cat([hidden[:1],hidden[:-1]],0)
        return dict(logits=self.encoder.output_layer(hidden),pitch=self.pitch(harmony),
            harmony=F.normalize(harmony,dim=-1),boundary=self.boundary(delta.abs()).squeeze(-1))


def paired_invariance(clean,processed,known):
    if not known.any():return clean.sum()*0
    return (clean[known]-processed[known]).square().sum(-1).mean()
