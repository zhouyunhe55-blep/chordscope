import torch
from torch import nn
from training.robustness.paired_model import PairedChordModel,paired_invariance
from evaluation.robustness.soft_boundary import decode
import numpy as np
import pytest


class Layer(nn.Module):
    def __init__(self):super().__init__();self.linear=nn.Linear(256,256)
    def forward(self,x,mask):return x+self.linear(x).tanh()


class Backbone(nn.Module):
    def __init__(self):
        super().__init__();self.conformer_layers=nn.ModuleList([Layer() for _ in range(4)])
        self.output_layer=nn.Linear(256,100)


def test_early_layers_and_auxiliaries_train_without_updating_frozen_later_layers():
    original=Backbone();model=PairedChordModel(original).train();out=model(torch.randn(8,252))
    (out['logits'].square().mean()+out['pitch'].square().mean()+out['boundary'].square().mean()).backward()
    assert model.encoder.conformer_layers[0].linear.weight.grad.abs().sum()>0
    assert all(p.grad is None for l in model.encoder.conformer_layers[2:] for p in l.parameters())
    assert all(p.grad is None for p in original.parameters())
    assert not any(l.training for l in model.encoder.conformer_layers[2:])


def test_unknown_frames_do_not_force_harmonic_representation_agreement():
    a=torch.tensor([[1.,0.],[1.,0.]]);b=torch.tensor([[1.,0.],[-1.,0.]])
    assert paired_invariance(a,b,torch.tensor([True,False]))==0
    assert paired_invariance(a,b,torch.tensor([True,True]))==2


def test_boundary_scores_are_soft_and_zero_strength_keeps_the_original_cost():
    obs=np.array([[0.,0.],[0.,10.],[0.,10.],[0.,10.],[0.,10.]],np.float32)
    a=decode(obs,['N','C:maj'],np.zeros(5),strength=0)
    b=decode(obs,['N','C:maj'],np.ones(5),strength=0)
    assert a==b and a[0]=='N'
    with pytest.raises(ValueError):decode(obs,['N','C:maj'],np.full(5,np.nan))
