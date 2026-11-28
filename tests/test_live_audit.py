"""Protect audit timing and frozen inputs from silent scoring changes."""
import json
import numpy as np
import pytest
from evaluation.robustness import live_audit as audit


def test_missing_audio_predictions_do_not_extend_last_chord():
    result = audit.labels_at([dict(start=1., end=2., label='D:maj')],
                             np.array([0.,1.,1.9,2.,3.]))
    assert result.tolist() == ['X','D:maj','D:maj','X','X']


def test_partial_last_interval_is_clipped_to_recording():
    segments = audit.intervals(['D:maj','D:maj','G:maj','G:maj'], .1, .25)
    assert segments == [dict(start=0.,end=.2,label='D:maj'),
                        dict(start=.2,end=.25,label='G:maj')]


def test_candidate_cannot_score_changed_reference(tmp_path,monkeypatch):
    audio=tmp_path/'audio.wav'; audio.write_bytes(b'fixed audio fixture')
    proxy=tmp_path/'proxy.json'; proxy.write_text('{}')
    manifest=dict(cases=[dict(audio=audio.name,audio_sha256=audit.digest(audio),
        proxy=proxy.name,proxy_sha256=audit.digest(proxy))])
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(audit,'OUTPUT',tmp_path)
    audit.check_manifest()
    proxy.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='Frozen input changed'):
        audit.check_manifest()


def test_protocol_does_not_claim_human_ground_truth():
    assert 'NOT_human_ground_truth' in audit.PARAMETERS['reference_type']
