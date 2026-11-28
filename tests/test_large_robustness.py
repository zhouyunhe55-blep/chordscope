"""Guard the larger experiment against timing and held-out-data leakage."""
import json
import numpy as np
import pytest
from training.robustness.large_prepare import cut_reference,split,EXCLUDED
from training.robustness.tone import TONE_SCHEMA
from training.robustness.tone_train import load
from evaluation.robustness.large_run import grouped_delta


def test_cut_reference_preserves_source_offset_and_unknown_tail():
    source=[dict(time=4.,duration=4.,value='D:maj'),dict(time=8.,duration=2.,value='G:maj')]
    assert cut_reference(source,5.,12.) == [dict(start=0.,end=3.,label='D:maj'),
        dict(start=3.,end=5.,label='G:maj'),dict(start=5.,end=7.,label='X')]


def test_all_players_and_parts_of_test_compositions_remain_held_out():
    for group in ('BN3','Funk3','Jazz2','Rock2','SS3'):assert split(group)=='test'
    for group in ('BN2','Funk2'):assert split(group)=='val'
    assert split('Jazz1')=='train'
    assert EXCLUDED=={'04_BN3-154-E_comp','04_Jazz1-200-B_comp'}


def test_training_loader_does_not_open_test_targets(tmp_path):
    np.savez(tmp_path/'train.npz',prefix=np.zeros((3,256),np.float32),
        cqt=np.zeros((3,252),np.float32),targets=np.zeros((3,6),np.int64),mask=np.ones(3,bool))
    rows=[dict(split='train',group_id='A',recording_id='a',condition='clean',clean_sha256='a',
        feature_schema=TONE_SCHEMA,cache='train.npz'),
        dict(split='test',group_id='B',recording_id='b',condition='clean',clean_sha256='b',
        feature_schema=TONE_SCHEMA,cache='INTENTIONALLY_MISSING_TEST_TARGETS.npz')]
    manifest=tmp_path/'manifest.jsonl';manifest.write_text('\n'.join(json.dumps(r) for r in rows))
    selected,data=load(manifest,{'train','val'})
    assert len(selected)==1 and set(data)=={('a','clean')}


def test_paired_composition_bootstrap_compares_same_performances():
    def row(method,correct):
        return dict(condition='clean',method=method,recording_id='one',group_id='Rock2',
            scores={'root':dict(correct_seconds=correct,evaluated_seconds=2.)})
    value=grouped_delta([row('C0',1.),row('C2',1.5)],'C2','clean','root')
    assert value['delta']==pytest.approx(.25)
    assert value['composition_bootstrap_ci95']==pytest.approx([.25,.25])
