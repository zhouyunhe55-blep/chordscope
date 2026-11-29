"""Explicit opt-in full-audio inference; does not alter the production engine."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from .native import Native,HOP,SR
from .paired_data import MODELS
from .paired_model import PairedChordModel
from .next_data import save,sha
from evaluation.robustness.paired_run import model_probabilities
from evaluation.robustness.next_run import decoder
from evaluation.robustness.live_audit import intervals


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('audio',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,choices=[20261129,20261130,20261131],default=20261129)
    p.add_argument('--method',choices=['supervised_pair','pair_invariant'],default='pair_invariant');a=p.parse_args()
    started=time.monotonic();native=Native(0)
    manifest=json.loads((MODELS/'complete.json').read_text())
    selected=next(r for r in manifest['runs'] if r['seed']==a.seed and r['method']==a.method)
    path=MODELS/selected['checkpoint']
    if sha(path)!=selected['sha256']:raise ValueError('Checkpoint changed')
    state=torch.load(path,map_location='cuda',weights_only=True)
    if state['encoder_sha256']!=native.sha256:raise ValueError('Wrong backbone')
    model=PairedChordModel(native.net.chordfor).cuda().eval();model.load_state_dict(state['state'])
    x,duration=native.cqt(a.audio);prob,_=model_probabilities(native,model,torch.from_numpy(x))
    labels=decoder().decode([np.maximum(v,1e-8) for v in prob],np.ones(len(x),dtype=int))
    chords=intervals(labels,HOP/SR,duration)
    cursor=0.
    for chord in chords:
        if abs(chord['start']-cursor)>.002 or chord['end']<=chord['start']:raise ValueError('Invalid output timing')
        cursor=chord['end']
    if abs(cursor-duration)>.002:raise ValueError('Truncated audio output')
    save(a.output,dict(engine='experimental-paired-v3',method=a.method,seed=a.seed,
        duration=duration,chords=chords,elapsed_seconds=time.monotonic()-started,
        checkpoint_sha256=sha(path),audio_sha256=sha(a.audio),production_model_changed=False,
        quality='experimental; not validated for deployment'))
    print('Complete',duration,'seconds;',len(chords),'intervals')


if __name__=='__main__':main()
