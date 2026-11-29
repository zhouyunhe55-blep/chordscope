"""Paired timbre invariance and extension sensitivity above a frozen backbone."""
import torch
from torch import nn
from torch.nn import functional as F
from .native import ROOT,SIZES

OUT=ROOT/'runs/robustness/dual-axis-v1'
DATA=OUT/'data'
METHODS=['supervised','invariant','dual_axis']
SEEDS=[20261201,20261202,20261203]


class ExtensionEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral=nn.Sequential(nn.Conv1d(252,48,5,padding=2),nn.SiLU(),nn.Conv1d(48,48,5,padding=2),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(317,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,14))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,cqt,hidden,base):
        single=cqt.ndim==2
        if single:cqt,hidden,base=cqt[None],hidden[None],base[None]
        spectrum=self.spectral((cqt/80).transpose(1,2)).transpose(1,2)
        p=base[...,:73].softmax(-1)
        root=torch.cat([p[...,:1],p[...,1:].reshape(*p.shape[:-1],6,12).sum(-2)],-1)
        delta=8*torch.tanh(self.head(torch.cat([spectrum,hidden,root],-1)))
        logits=torch.cat([base[...,:86],base[...,86:]+delta],-1)
        return logits[0] if single else logits


def supervised(logits,targets):
    values=[]
    for k,part in enumerate(logits.split(SIZES,-1)):
        if k<2:continue
        use=targets[...,k]>=0
        if use.any():values.append(F.cross_entropy(part[use],targets[...,k][use]))
    return torch.stack(values).mean() if values else logits.sum()*0


def invariant_loss(logits,targets):
    values=[]
    # Views: A-clean,A-changed,B-clean,B-changed. Never align A with B here.
    for k,part in enumerate(logits.split(SIZES,-1)):
        if k<2:continue
        for a,b in [(0,1),(2,3)]:
            use=(targets[a,:,k]>=0)&(targets[b,:,k]==targets[a,:,k])
            if use.any():
                p,q=part[a,use].softmax(-1),part[b,use].softmax(-1);m=(p+q)/2
                values.append((F.kl_div(m.clamp_min(1e-8).log(),p,reduction='batchmean')+F.kl_div(m.clamp_min(1e-8).log(),q,reduction='batchmean'))/2)
    return torch.stack(values).mean() if values else logits.sum()*0


def sensitivity_loss(logits,targets):
    values=[]
    for k,part in enumerate(logits.split(SIZES,-1)):
        if k<2:continue
        for a,b in [(0,2),(1,3)]:
            use=(targets[a,:,k]==0)&(targets[b,:,k]>0)
            if use.any():
                cls=targets[b,use,k,None]
                odds_a=part[a,use].gather(-1,cls).squeeze(-1)-part[a,use,0]
                odds_b=part[b,use].gather(-1,cls).squeeze(-1)-part[b,use,0]
                values.append(F.relu(.7-(odds_b-odds_a)).mean())
    return torch.stack(values).mean() if values else logits.sum()*0
