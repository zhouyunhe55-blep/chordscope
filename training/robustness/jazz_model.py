"""NNLS feature diagnostic with soft predicted-root conditioning; no gold roots."""
import torch
from torch import nn
from torch.nn import functional as F

EXT_SIZES=(4,4,3,3)


class JazzRoot(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(49,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.root=nn.Linear(64,13);self.quality=nn.Linear(64,7)
    def forward(self,x):
        hidden=self.encoder(x);return hidden,self.root(hidden),self.quality(hidden)


def soft_align(profiles,root_probabilities):
    if profiles.shape[-1]!=48 or root_probabilities.shape[-1]!=13:raise ValueError('Invalid pitch/root shapes')
    blocks=profiles.reshape(-1,4,12)
    index=(torch.arange(12,device=profiles.device)[:,None]+torch.arange(12,device=profiles.device)[None,:])%12
    rotated=blocks[:,:,index]
    weights=root_probabilities[:,1:];weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
    return torch.einsum('bfrp,br->bfp',rotated,weights).reshape(-1,48)


class JazzExtensions(nn.Module):
    def __init__(self,conditioned=False):
        super().__init__();self.conditioned=conditioned
        self.network=nn.Sequential(nn.Linear(113,96),nn.SiLU(),nn.Linear(96,sum(EXT_SIZES)))
    def forward(self,x,hidden,root_logits):
        probabilities=root_logits.softmax(-1)
        profile=soft_align(x[:,:48],probabilities) if self.conditioned else x[:,:48]
        return self.network(torch.cat([hidden,profile,probabilities[:,:1]],-1))


def masked_loss(logits,targets):
    losses=[]
    for k,p in enumerate(logits.split(EXT_SIZES,-1)):
        known=targets[:,k]>=0
        if known.any():losses.append(F.cross_entropy(p[known],targets[known,k]))
    return torch.stack(losses).mean() if losses else logits.sum()*0
