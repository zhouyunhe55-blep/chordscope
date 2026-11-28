"""Behavioral checks for leakage, label semantics, effects and fusion fallbacks."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from training.robustness.augment import apply
from training.robustness.models import ComponentGate, supervised, consistency
from training.robustness.native import Native, SIZES, ROOT
from training.robustness.prepare import validate_splits, validate_intervals
from evaluation.robustness.metrics import chord_scores, boundaries


def test_effects_are_repeatable_and_keep_sample_count():
    sr = 16000
    t = np.arange(sr)/sr
    audio = (.2*np.sin(2*np.pi*220*t)+.12*np.sin(2*np.pi*277.18*t))[:, None].astype(np.float32)
    for condition in ('overdrive', 'room_noise', 'unseen_hardclip'):
        a, ma = apply(audio, sr, condition, 4)
        b, mb = apply(audio, sr, condition, 4)
        assert np.array_equal(a, b) and ma == mb
        assert a.shape == audio.shape and np.isfinite(a).all()
        assert not np.allclose(a, audio)
        assert np.max(np.abs(a)) <= .981
    with pytest.raises(ValueError):
        apply(audio, sr, 'missing')


@pytest.mark.parametrize('key', ['group_id', 'recording_id', 'clean_sha256'])
def test_all_variants_of_a_source_cannot_leak_across_splits(key):
    a = dict(group_id='songA', recording_id='a', clean_sha256='hashA', split='train')
    b = dict(group_id='songB', recording_id='b', clean_sha256='hashB', split='test')
    b[key] = a[key]
    with pytest.raises(ValueError, match='leakage'):
        validate_splits([a, b])


def test_reference_gaps_and_overlaps_are_rejected():
    for end in (.5, 1.5):
        with pytest.raises(ValueError):
            validate_intervals([dict(start=0, end=end), dict(start=1, end=2)], 2)


def test_native_bass_and_no_chord_targets():
    if not (ROOT/'vendor/ChordFormer/complex_chord.py').is_file():
        pytest.skip('Install the pinned ChordFormer source to check native label semantics')
    spec = importlib.util.spec_from_file_location('test_complex_chord', ROOT/'vendor/ChordFormer/complex_chord.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    native = Native.__new__(Native)
    native.chord = module.Chord
    y = native.targets([dict(start=0, end=.03, label='C:maj/3'),
                        dict(start=.03, end=1, label='N')], 4)
    assert y[0].tolist() == [1, 5, 0, 0, 0, 0]
    assert y[-1].tolist() == [0, 0, -100, -100, -100, -100]


@pytest.mark.parametrize('shared', [True, False])
def test_missing_views_receive_zero_weight_and_one_view_fallback(shared):
    gate = ComponentGate(shared=shared)
    logits = torch.randn(8, 3, sum(SIZES), requires_grad=True)
    available = torch.tensor([[True, False, False]]*8)
    probs, weights = gate(logits, available)
    assert torch.equal(weights[:, :, 0], torch.ones(8, 6))
    assert torch.count_nonzero(weights[:, :, 1:]) == 0
    for p, q in zip(probs, logits.split(SIZES, -1)):
        assert torch.allclose(p, q[:, 0].softmax(-1))
        assert torch.allclose(p.sum(-1), torch.ones(8))
    sum(p.square().sum() for p in probs).backward()
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        gate(logits, torch.zeros_like(available))


def test_component_gate_can_select_different_sources_per_head():
    gate = ComponentGate()
    with torch.no_grad():
        gate.network[-1].bias[0] = 4
        gate.network[-1].bias[4] = 4
    _, weights = gate(torch.zeros(2, 3, 100), torch.ones(2, 3, dtype=torch.bool))
    assert (weights[:, 0].argmax(-1) == 0).all()
    assert (weights[:, 1].argmax(-1) == 1).all()


def test_unknown_labels_and_untrusted_teacher_do_not_train_consistency():
    clean = torch.randn(4, 100, requires_grad=True)
    changed = torch.randn(4, 100, requires_grad=True)
    unknown = torch.full((4, 6), -100)
    zero = supervised(changed, unknown)+consistency(clean, changed, unknown,
                           torch.ones(4, dtype=torch.bool), clean.detach())
    assert float(zero.detach()) == 0
    zero.backward()
    assert torch.count_nonzero(changed.grad) == 0


def test_metrics_do_not_count_unknown_reference_as_correct():
    result = chord_scores(['C:maj', 'X', 'C:maj7'], ['C:maj', 'G:maj', 'C:maj'], np.array([1., 9., 1.]))
    assert result['root']['accuracy'] == 1
    assert result['root']['evaluated_seconds'] == 2
    assert result['sevenths']['accuracy'] == .5
    assert result['coverage']['unknown_reference_seconds'] == 9


def test_boundaries_match_one_to_one():
    labels = ['C:maj']*10+['G:maj']+['C:maj']+['G:maj']*20
    intervals = [dict(start=0., end=.25, label='C:maj'), dict(start=.25, end=1, label='G:maj')]
    result = boundaries([], labels, intervals, .1)
    assert result['reference_count'] == 1
    assert result['predicted_count'] == 3
    assert result['matched_count'] == 1
