import numpy as np
import torch
from training.robustness.jazz_annotations import targets,tune_id,split
from training.robustness.jazz_features import contextual_features
from training.robustness.jazz_model import JazzRoot,JazzExtensions,soft_align,masked_loss
from evaluation.robustness.jazz_features import counts,rates


def test_unwritten_jazz_extensions_and_walking_bass_are_unknown():
    t=targets('C:7')
    assert t['partial'][2]==2 and t['partial'][3:]==[-100]*3
    assert t['partial'][1]==-100 and t['strict'][1]==1
    assert targets('Bb')['partial'][2:]==[-100]*4
    assert targets('C:7(b9)')['partial'][3]==3
    assert targets('C:13')['partial'][4]==-100
    assert targets('C:13')['partial'][5]==1
    assert targets('C:7/3')['partial'][1]==5  # Harte bass is a relative degree.


def test_no_chord_is_known_negative_but_not_a_harmonic_absence_example():
    assert targets('N')['partial']==[0]*6
    assert targets('X')['partial']==[-100]*6


def test_unicode_tune_groups_are_stable_across_recording_versions():
    assert tune_id('The Girl From Ipanema')==tune_id('Girl from Ipanema')
    assert tune_id('Bags’ Groove')==tune_id("Bags' Groove")
    assert split('The Girl From Ipanema')==split('Girl from Ipanema')


def test_predicted_root_alignment_is_soft_and_differentiable():
    x=torch.arange(48,dtype=torch.float32)[None];p=torch.zeros(1,13);p[0,3]=1
    out=soft_align(x,p)
    torch.testing.assert_close(out[0,:12],torch.tensor([2,3,4,5,6,7,8,9,10,11,0,1],dtype=torch.float32))
    root=JazzRoot();head=JazzExtensions(True);h,r,q=root(torch.randn(6,49));y=head(torch.randn(6,49),h,r)
    y.square().mean().backward();assert torch.isfinite(y).all()


def test_missing_fields_do_not_supply_negative_training_loss():
    x=torch.randn(4,14,requires_grad=True);target=torch.full((4,4),-100)
    assert masked_loss(x,target)==0
    target[:,0]=2;loss=masked_loss(x,target);loss.backward()
    assert x.grad[:,4:].abs().sum()==0


def test_unwritten_extension_proposal_is_not_a_false_positive_metric():
    c=counts(np.array([1]),np.array([1]),np.array([[2,1,0,0]]),np.array([1]),np.array([1]),
        np.array([[2,0,0,0]]),np.array([[2,-100,-100,-100]]),np.array([1.]))
    r=rates(c)
    assert r['ninth_unwritten_proposal_rate']==1 and r['ninth_N_false_extension_rate'] is None


def test_explicit_lower_extensions_remain_known_in_thirteenth_symbols():
    assert targets('C:13(9,#11)')['partial'][3:]==[1,2,1]
    assert targets('C:11')['partial'][3]==-100 and targets('C:11')['partial'][4]==1


def test_context_features_handle_silence_and_joint_recall_requires_correct_root():
    x=contextual_features(np.zeros((20,12)),.04644)
    assert x.shape==(20,49) and np.isfinite(x).all() and not x.any()
    c=counts(np.array([2]),np.array([1]),np.array([[2,1,0,0]]),np.array([1]),np.array([1]),
        np.array([[2,1,0,0]]),np.array([[2,1,-100,-100]]),np.array([1.]))
    r=rates(c)
    assert r['ninth_explicit_type_recall']==1 and r['ninth_root_joint_recall']==0
