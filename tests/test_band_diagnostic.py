import numpy as np
import pretty_midi
import pytest
from evaluation.robustness.mix_diagnostic import perturb,CONDITIONS,rms
from training.robustness.band_pilot import classify,pedal_end,reference_from_midi


def test_single_factor_effects_preserve_duration_and_are_deterministic():
    sr=8000;t=np.arange(16001)/sr
    x=(.12*np.sin(2*np.pi*220*t)).astype(np.float32)
    d=np.random.default_rng(8).normal(0,.1,len(t)).astype(np.float32)
    for condition in CONDITIONS[:8]:
        a=perturb(x,d,condition,sr=sr);b=perturb(x,d,condition,sr=sr)
        assert a.shape==x.shape and np.isfinite(a).all() and abs(a).max()<=.981
        np.testing.assert_array_equal(a,b)
    y=perturb(x,d,'drums_minus6',sr=sr)
    assert rms(y-x)/rms(x)==pytest.approx(10**(-6/20),rel=1e-5)


def test_whole_mix_pitch_union_must_have_unique_harmonic_interpretation():
    assert classify([48,64,67])=='C:maj/1'
    assert classify([48,64,67,71])=='C:maj7/1'
    assert classify([48,64,67,69])=='X'  # C6 versus Am7
    assert classify([48,64,66,67])=='X'  # additional contradictory harmonic pitch
    assert classify([48,52,56])=='X'  # symmetric augmented roots


def test_sustain_pedal_extends_notes_and_pitch_bend_regions_are_unknown():
    i=pretty_midi.Instrument(0)
    i.notes=[pretty_midi.Note(90,p,0,1) for p in [48,64,67]]
    i.control_changes=[pretty_midi.ControlChange(64,127,.5),pretty_midi.ControlChange(64,0,2)]
    assert pedal_end(i,i.notes[0],3)==2
    ref=reference_from_midi([i],3)
    assert any(r['label']=='C:maj/1' and r['end']>1.5 for r in ref)
    i.pitch_bends=[pretty_midi.PitchBend(100,0),pretty_midi.PitchBend(0,2)]
    assert all(r['label']=='X' for r in reference_from_midi([i],3))


def test_pitch_bend_on_a_silent_instrument_does_not_mask_other_stems():
    guitar=pretty_midi.Instrument(30);guitar.notes=[pretty_midi.Note(90,60,0,.2)]
    guitar.pitch_bends=[pretty_midi.PitchBend(100,0)]
    piano=pretty_midi.Instrument(0);piano.notes=[pretty_midi.Note(90,p,1,2) for p in [48,64,67]]
    assert any(r['label']=='C:maj/1' for r in reference_from_midi([guitar,piano],3))
