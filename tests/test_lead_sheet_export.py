from training.lead_sheet import select_voice


def test_single_voice_keeps_actual_melody_chords_meter_changes_and_key():
    abc='X:1\nM:4/4\nV: Vocal clef=treble\nV: Ins clef=treble\nK:C\nV: Vocal\n"C"C4|\nV: Ins\nE4|\nV: Vocal\nM:3/4\nK:G\n"G"D3|\nV: Ins\nM:3/4\nK:G\nB3|\n'
    vocal=select_voice(abc,'Vocal')
    assert 'V: Ins' not in vocal and 'E4' not in vocal and 'B3' not in vocal
    assert '"C"C4' in vocal and '"G"D3' in vocal
    assert 'M:3/4\nK:G' in vocal and 'M:4/4' in vocal
    ins=select_voice(abc,'Ins')
    assert 'V: Vocal' not in ins and 'E4' in ins and 'B3' in ins
