import numpy as np
import torch
import mir_eval.chord
from training.robustness.native import vendor_context,SIZES
from training.robustness.complex_catalog import candidates,shared_targets
from training.robustness.complex_data import arrangement
from training.robustness.complex_train import presence_loss
from training.robustness.complex_omission import omission
from evaluation.robustness.complex_run import measure,structures


def test_ambiguous_sixth_and_minor_seventh_do_not_force_one_root():
    labels=candidates([48,52,55,57])
    assert 'C:maj6/1' in labels and 'A:min7/b3' in labels
    with vendor_context():
        from complex_chord import Chord
        target=shared_targets(labels,Chord)
    assert target[0]==-100 and target[1]==1 and target[2]==-100 and target[5]==-100


def test_symmetric_diminished_seventh_keeps_four_roots_and_the_actual_bass():
    labels=candidates([48,51,54,57])
    assert len(labels)==4
    with vendor_context():
        from complex_chord import Chord
        target=shared_targets(labels,Chord)
    assert target[0]==-100 and target[1]==1 and target[2]==3


def test_procedural_splits_are_deterministic_and_hold_out_instrument_programs():
    a=arrangement('maj9',3);b=arrangement('maj9',3);v=arrangement('maj9',96);t=arrangement('maj9',108)
    assert a==b and len({x['symbolic_fingerprint'] for x in [a,v,t]})==3
    assert [x['split'] for x in [a,v,t]]==['train','val','test']
    assert len({x['program'] for x in [a,v,t]})==3
    assert all(e['intended'] in e['candidates'] for x in [a,v,t] for e in x['events'])


def test_extension_presence_loss_ignores_unknown_components_and_is_differentiable():
    x=torch.zeros(3,sum(SIZES),requires_grad=True);y=torch.full((3,6),-100)
    assert presence_loss(x,y)==0
    y[:,2]=torch.tensor([0,1,2]);loss=presence_loss(x,y);loss.backward()
    assert torch.isfinite(loss) and x.grad.abs().sum()>0
    assert x.grad[:,:sum(SIZES[:2])].abs().sum()==0


def test_omitted_fifth_can_make_a_simple_chord_genuinely_compatible():
    row=arrangement('maj6',108);changed=omission(row)
    assert changed is not None and 'A:min/b3' in changed['events'][0]['candidates']
    assert len(row['events'][0]['notes'])>len(changed['events'][0]['notes'])
    assert changed['split']=='test' and row['symbolic_fingerprint']!=changed['symbolic_fingerprint']


def test_compatible_simple_interpretation_is_not_counted_as_extension_downgrade():
    with vendor_context():
        from complex_chord import Chord
        get=lambda s:tuple(map(int,Chord(s).to_numpy()))
        c=measure([['C:maj6/1','A:min/b3']],['A:min/b3'],[1.],get)
    assert c['complex_correct_seconds']==1 and c['triad_downgrade_seconds']==0


def test_pitch_class_audit_retains_extensions_above_the_octave():
    root,bitmap,bass=mir_eval.chord.encode('C:maj(9)',reduce_extended_chords=True)
    assert set(np.flatnonzero(bitmap))=={0,2,4,7}


def test_parser_readable_power_and_single_note_labels_are_not_head_representable():
    with vendor_context():
        from complex_chord import Chord
        class NativeStub:chord=Chord
        get=structures(NativeStub())
        assert get('C:5') is None and get('C:(1,5,#11)') is None and get('C:(1,6)') is None
        assert get('C:maj9') is not None and get('N') is not None
