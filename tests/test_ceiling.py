import numpy as np
import pytest
from evaluation.robustness.ceiling import reference_boundary_decode


def test_oracle_uses_acoustic_scores_and_times_without_reference_labels():
    score=np.array([[4.,0.],[0.,3.],[0.,3.],[4.,0.]])
    assert reference_boundary_decode(score,['D:maj','G:maj'],[0.,2.,4.],1.)==['D:maj']*2+['D:maj']*2
    assert reference_boundary_decode(score,['D:maj','G:maj'],[0.,1.,3.,4.],1.)==['D:maj','G:maj','G:maj','D:maj']


def test_invalid_time_order_and_zero_length_boundaries_are_rejected():
    for edges in ([0.,2.,1.],[1.,2.],[0.,0.,1.]):
        with pytest.raises(ValueError):reference_boundary_decode(np.ones((3,2)),['D:maj','G:maj'],edges,1.)
