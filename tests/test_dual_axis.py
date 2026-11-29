import torch
from training.robustness.dual_axis import ExtensionEvidence,invariant_loss,sensitivity_loss


def example():
    torch.manual_seed(9)
    return torch.randn(4,12,252),torch.randn(4,12,256),torch.randn(4,12,100)


def test_zero_initialization_exactly_preserves_all_native_logits():
    x,h,b=example();model=ExtensionEvidence()
    assert torch.equal(model(x,h,b),b)
    assert torch.equal(model(x[0],h[0],b[0]),b[0])


def test_residual_cannot_modify_root_triad_or_bass():
    x,h,b=example();model=ExtensionEvidence()
    torch.nn.init.normal_(model.head[-1].weight)
    result=model(x,h,b)
    assert torch.equal(result[...,:86],b[...,:86])
    assert not torch.equal(result[...,86:],b[...,86:])


def test_unknown_components_provide_no_pair_constraints():
    _,_,logits=example();logits.requires_grad_();unknown=torch.full((4,12,6),-100)
    loss=invariant_loss(logits,unknown)+sensitivity_loss(logits,unknown)
    assert loss.item()==0
    loss.backward();assert torch.equal(logits.grad,torch.zeros_like(logits))


def test_sensitivity_pushes_true_added_extension_up_and_original_down():
    logits=torch.zeros(4,12,100,requires_grad=True);targets=torch.full((4,12,6),-100)
    targets[:2,:,3]=0;targets[2:,:,3]=1
    loss=sensitivity_loss(logits,targets);loss.backward()
    # ninth starts at90, class1 index91
    assert (logits.grad[2:,:,91]<0).all() and (logits.grad[:2,:,91]>0).all()
    assert torch.equal(logits.grad[...,:86],torch.zeros_like(logits.grad[...,:86]))


def test_invariance_only_aligns_same_harmony_across_timbre():
    logits=torch.zeros(4,12,100);targets=torch.zeros(4,12,6,dtype=torch.long)
    logits[2:,:,91]=8
    assert abs(float(invariant_loss(logits,targets)))<1e-6
