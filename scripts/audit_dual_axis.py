"""Audit pairing and split provenance without choosing models on test scores."""
import hashlib
import json
import numpy as np
from training.robustness.dual_axis import OUT,DATA
from training.robustness.dual_axis_run import read,real_rows
from training.robustness.native import SIZES
from training.robustness.next_data import save,sha


def main():
    rows=read(DATA/'manifest.json');fingerprints={};checked=0;ambiguous=[]
    for row in rows:
        a,b=row['notes'];assert b[:-1]==a and len(b)==len(a)+1
        assert b[-1]['pitch']%12 not in {n['pitch']%12 for n in a}
        base=min(n['pitch'] for n in a)
        key=hashlib.sha256(json.dumps([{**n,'pitch':n['pitch']-base} for n in a],sort_keys=True).encode()).hexdigest()
        assert key not in fingerprints,'Repeated/transposed underlying performance'
        fingerprints[key]=row['split']
        path=DATA/row['cache'];assert sha(path)==row['cache_sha256']
        with np.load(path) as z:
            x,y=z['cqt'],z['targets'];assert x.shape[:2]==y.shape[:2] and x.shape[0]==4 and x.shape[-1]==252
            assert np.isfinite(x).all()
            for k,size in enumerate(SIZES):assert ((y[...,k]==-100)|((y[...,k]>=0)&(y[...,k]<size))).all()
            assert np.array_equal(y[0],y[1]) and np.array_equal(y[2],y[3])
            changed=(y[0,:,2:]==0)&(y[2,:,2:]>0)
            if not changed.any():ambiguous.append(row['id'])
        checked+=1
    real=real_rows();groups={}
    for r in real:
        assert groups.setdefault(r['group_id'],r['split'])==r['split'],'Real group crosses splits'
    result=dict(pairs_checked=checked,transposition_normalized_performance_duplicates=0,
        same_harmony_timbre_targets_identical=True,all_pairs_physically_add_a_new_pitch_class=True,
        pairs_with_unambiguous_supervised_extension_change=checked-len(ambiguous),
        ambiguous_extension_pairs_ignored_by_sensitivity_loss=ambiguous,
        real_group_split_conflicts=0,one_soundfont_not_fully_independent_timbres=True,
        known_limitations=['no real melody-passing-note control in v1','no verified real concert test',
            'real evaluation reuses previously inspected development material'],manifest_sha256=sha(DATA/'manifest.json'))
    save(OUT/'data-audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
