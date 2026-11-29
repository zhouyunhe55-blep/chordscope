import hashlib
import json
import numpy as np
import pretty_midi
from scripts.download_band100 import verified
from training.robustness.band100 import fingerprint,pitch_targets
from training.robustness.native import HOP,SR
from training.robustness.band100_loader import BandWindows
from training.robustness.next_data import sha
import pytest


def midi(pitches,shift=0,offset=0):
    m=pretty_midi.PrettyMIDI();i=pretty_midi.Instrument(0)
    i.notes=[pretty_midi.Note(90,p+shift,.2+offset,1.2+offset) for p in pitches];m.instruments.append(i)
    return m


def test_pinned_mirror_hash_checks_both_git_blobs_and_lfs_content():
    data=b'MIDI example'
    git=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert verified(data,dict(size=len(data),oid=git))
    assert verified(data,dict(size=len(data),lfs=dict(oid=hashlib.sha256(data).hexdigest())))
    assert not verified(data+b'x',dict(size=len(data),oid=git))
    assert not verified(data,dict(size=len(data),oid='bad'))


def test_composition_fingerprint_detects_transposition_and_leading_silence_duplicates():
    assert fingerprint(midi([48,64,67]))==fingerprint(midi([48,64,67],shift=2,offset=4))
    assert fingerprint(midi([48,64,67]))!=fingerprint(midi([48,63,67]))


def test_dense_pitch_targets_preserve_nonchord_notes_without_inventing_chord_labels():
    m=midi([48,64,66,67]);frames=65;times=np.arange(frames)*HOP/SR
    pitch,bass,known=pitch_targets(m.instruments,frames,1.5)
    middle=int(np.flatnonzero((times>.5)&(times<.7))[0])
    assert set(np.flatnonzero(pitch[middle]))=={0,4,6,7}
    assert bass[middle]==1 and known[middle]
    silent=int(np.flatnonzero(times<.1)[0])
    assert not pitch[silent].any() and bass[silent]==0 and known[silent]
    edge=int(np.argmin(abs(times-.2)))
    assert not known[edge]


def test_drums_are_not_harmonic_supervision_and_active_bends_are_masked():
    m=midi([48,64,67]);drum=pretty_midi.Instrument(0,is_drum=True)
    drum.notes=[pretty_midi.Note(100,38,0,2)];m.instruments.append(drum)
    m.instruments[0].pitch_bends=[pretty_midi.PitchBend(100,.3),pretty_midi.PitchBend(0,.9)]
    times=np.arange(65)*HOP/SR;pitch,bass,known=pitch_targets(m.instruments,65,1.5)
    at=int(np.argmin(abs(times-.5)))
    assert not known[at] and pitch[at,2]==0
    assert known[int(np.argmin(abs(times-1.0)))]


def test_window_loader_seals_splits_and_masks_short_clip_padding(tmp_path):
    cache=tmp_path/'tiny.npz'
    np.savez_compressed(cache,cqt=np.ones((6,252),np.float32),chord_targets=np.zeros((6,6),np.int64),
        pitch_targets=np.ones((6,12),np.float32),bass_targets=np.ones(6,np.int64),
        pitch_known=np.ones(6,bool),chord_known=np.ones(6,bool),frame_weights=np.ones(6,np.float32))
    rows=[dict(id=s,split=s,cache=cache.name,cache_sha256=sha(cache)) for s in ['train','test']]
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(rows))
    (tmp_path/'summary.json').write_text(json.dumps(dict(manifest_sha256=sha(manifest))))
    train=BandWindows(tmp_path,frames=10)
    item=train[0]
    assert item['cqt'].shape==(10,252) and item['split']=='train'
    assert not item['pitch_known'][6:].any() and not item['chord_known'][6:].any()
    assert (item['chord_targets'][6:]==-100).all() and item['frame_weights'][6:].sum()==0
    with pytest.raises(ValueError):BandWindows(tmp_path,split='test')
    assert BandWindows(tmp_path,split='test',allow_test=True)[0]['split']=='test'
    manifest.write_text('[]')
    with pytest.raises(ValueError):BandWindows(tmp_path)
