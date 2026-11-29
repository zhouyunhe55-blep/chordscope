from types import SimpleNamespace
import pytest
from training.robustness.paired_data import midi_reference


def note(pitch,start=.1,end=3.8,velocity=100):
    return SimpleNamespace(pitch=pitch,start=start,end=end,velocity=velocity)


def test_complete_midi_pitch_set_yields_root_and_inversion_without_audio_model():
    reference,events,discarded=midi_reference([note(64),note(67),note(72)],'maj',4.)
    assert events[0]['label']=='C:maj/3'
    assert events[0]['pitch_classes']==[0,4,7]
    assert reference[0]['label']=='X' and reference[-1]['label']=='X'


def test_missing_note_is_unknown_instead_of_inventing_chord():
    reference,events,discarded=midi_reference([note(64),note(67)],'maj',4.)
    assert not events and reference==[dict(start=0.,end=4.,label='X')]
    assert discarded['incomplete_or_ambiguous_pitch_set']==1


def test_short_midi_ghost_does_not_change_valid_chord():
    _,events,_=midi_reference([note(60),note(64),note(67),note(61,end=.12,velocity=10)],'maj',4.)
    assert events[0]['label']=='C:maj/1'


def test_major_seventh_and_minor_seventh_keep_different_quality():
    _,a,_=midi_reference([note(p) for p in [60,64,67,71]],'Maj7',4.)
    _,b,_=midi_reference([note(p) for p in [60,63,67,70]],'m7',4.)
    assert a[0]['label']=='C:maj7/1' and b[0]['label']=='C:min7/1'


def test_nonzero_start_and_variable_chord_timing_do_not_lose_dominant_sevenths():
    notes=[note(p,start=.7+i*.07,end=4.5) for i,p in enumerate([51,58,61,67])]
    notes += [note(p,start=4.88+i*.06,end=8.4) for i,p in enumerate([52,59,62,68])]
    _,events,_=midi_reference(notes,'7',9.)
    assert len(events)==2
    assert events[0]['label'].startswith('Eb:7')
    assert events[1]['label'].startswith('E:7')
