"""Explicit harmonic templates, compatible aliases and additive decoder vocabulary."""
from functools import lru_cache
import numpy as np
from .native import ROOT,vendor_context
from .next_data import save,sha

OUT=ROOT/'runs/robustness/complex-training-v1'
FAMILIES={'maj':[0,4,7],'min':[0,3,7],'7':[0,4,7,10],'maj7':[0,4,7,11],
    'min7':[0,3,7,10],'hdim7':[0,3,6,10],'dim7':[0,3,6,9],
    'maj(9)':[0,4,7,14],'9':[0,4,7,10,14],'maj9':[0,4,7,11,14],
    'min9':[0,3,7,10,14],'11':[0,4,7,10,14,17],'min11':[0,3,7,10,14,17],
    '13':[0,4,7,10,14,17,21],'7(b9)':[0,4,7,10,13],'7(#9)':[0,4,7,10,15],
    'maj7(#11)':[0,4,7,11,18],'maj(#11)':[0,4,7,18],
    'maj6':[0,4,7,9],'min6':[0,3,7,9],'sus4':[0,5,7]}
PITCHES=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
DEGREES=['1','b2','2','b3','3','4','b5','5','#5','6','b7','7']


def candidates(pitches):
    pcs={p%12 for p in pitches};bass=min(pitches)%12
    return [PITCHES[root]+':'+quality+'/'+DEGREES[(bass-root)%12]
        for root in range(12) for quality,intervals in FAMILIES.items()
        if {(root+p)%12 for p in intervals}==pcs]


def shared_targets(labels,chord):
    arrays=np.stack([chord(label).to_numpy().astype(np.int64) for label in labels])
    arrays[:,1]+=1
    result=arrays[0].copy();result[~(arrays==arrays[0]).all(0)]=-100
    result[result<0]=-100
    return result


def vocabulary():
    OUT.mkdir(parents=True,exist_ok=True)
    original=ROOT/'vendor/ChordFormer/data/full_chord_list.txt'
    lines=original.read_text().splitlines();added=[]
    with vendor_context():
        from complex_chord import Chord
        structures={tuple(Chord(label).to_numpy()) for label in lines if label!='N'}
        initial=len(structures)
        for quality,intervals in FAMILIES.items():
            for pc in sorted({p%12 for p in intervals}):
                label='C:'+quality+'/'+DEGREES[pc];array=tuple(Chord(label).to_numpy())
                if -2 in array:raise ValueError('Unsupported generated chord '+label)
                if array not in structures:structures.add(array);lines.append(label);added.append(label)
    path=OUT/'expanded-vocabulary.txt';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(OUT/'vocabulary.json',dict(original_sha256=sha(original),expanded_sha256=sha(path),
        original_unique_C_structures=initial,added_unique_C_structures=len(added),added=added,
        selection='predeclared harmonic families and chord-tone bass inversions; no test reference labels used',
        original_entries_retained=True,probability_boost=False,production_changed=False))
    return path


if __name__=='__main__':print(vocabulary())
