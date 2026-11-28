"""Tone conditioning, freeze semantics and external interval normalization."""
import numpy as np
import pytest
import torch
from torch import nn
from training.robustness.tone import ToneAdapter, ToneModel, tone_statistics
from training.sheetsage2 import chord_intervals
from evaluation.robustness.metrics import chord_scores


def test_zero_modulation_is_identity_for_arbitrary_tone_statistics():
    adapter = ToneAdapter()
    x = torch.randn(2, 17, 256)
    assert torch.equal(adapter(x, torch.randn(2, 16)), x)


def test_tone_statistics_handle_a_single_silent_frame():
    s = tone_statistics(torch.zeros(2, 1, 252))
    assert s.shape == (2, 16) and torch.isfinite(s).all()
    with pytest.raises(ValueError):
        tone_statistics(torch.zeros(2, 1, 251))


def test_tone_only_training_does_not_update_native_parameters():
    layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, dropout=0.)
    head = nn.Linear(256, 100)
    model = ToneModel(layer, head, 'C3')
    model(torch.randn(1, 8, 256), torch.randn(1, 16)).square().mean().backward()
    assert all(p.grad is None for p in model.last_block.parameters())
    assert all(p.grad is None for p in model.output_head.parameters())
    assert model.adapter.modulation.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in layer.parameters())


def test_encoder_adaptation_includes_real_last_block_parameters():
    layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, dropout=0.)
    model = ToneModel(layer, nn.Linear(256, 100), 'C2')
    model(torch.randn(1, 8, 256), torch.randn(1, 16)).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.last_block.parameters())


def test_missing_external_predictions_are_unknown_and_penalized():
    intervals = chord_intervals('1 2 C:maj\n', 3.)
    assert [(x['start'],x['end'],x['label']) for x in intervals] == [(0.,1.,'X'),(1.,2.,'C:maj'),(2.,3.,'X')]
    result = chord_scores(['C:maj','N'],['X','X'],np.array([1.,1.]))
    assert result['root']['accuracy'] == 0
    assert result['root']['evaluated_seconds'] == 2


def test_unknown_reference_is_excluded_but_unknown_estimate_is_not():
    result = chord_scores(['X','C:maj'],['C:maj','X'],np.array([9.,1.]))
    assert result['root']['accuracy'] == 0
    assert result['root']['evaluated_seconds'] == 1


def test_unsupported_external_label_is_retained_in_raw_field():
    interval = chord_intervals('0 1 H:maj\n',1.)[0]
    assert interval['label'] == 'X' and interval['raw_label'] == 'H:maj'
    assert interval['parse_status'] == 'unsupported'


def test_external_overlaps_and_nonfinite_time_fail_closed():
    for text in ['0 2 C:maj\n1 3 G:maj\n','nan 1 C:maj\n']:
        with pytest.raises(ValueError):
            chord_intervals(text,3.)
    assert chord_intervals('',1.)[0]['label'] == 'X'


def test_small_serialization_rounding_does_not_leave_gaps():
    intervals = chord_intervals('0 1 C:maj\n1.00005 2 G:maj\n',2.)
    assert intervals[0]['end'] == intervals[1]['start'] == 1.
