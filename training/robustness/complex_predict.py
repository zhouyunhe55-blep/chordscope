"""Explicit experimental inference, without changing the web engine."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from .native import Native,HOP,SR,vendor_context
from .paired_model import PairedChordModel
from .complex_catalog import OUT
from .complex_train import MODELS,METHODS,SEEDS
from .next_data import save,sha
from evaluation.robustness.paired_run import model_probabilities
from evaluation.robustness.live_audit import intervals


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('audio',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--method',choices=METHODS,default='extension_presence');p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0]);a=p.parse_args()
    started=time.monotonic();native=Native(0);complete=json.loads((MODELS/'complete.json').read_text())
    run=next(r for r in complete['runs'] if r['method']==a.method and r['seed']==a.seed);path=MODELS/run['checkpoint']
    if sha(path)!=run['sha256']:raise ValueError('Checkpoint changed')
    state=torch.load(path,map_location='cuda',weights_only=True)
    if state['encoder_sha256']!=native.sha256:raise ValueError('Backbone changed')
    model=PairedChordModel(native.net.chordfor).cuda().eval();model.load_state_dict(state['state'])
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        decoder=XHMMDecoder(template_file=str(OUT/'expanded-vocabulary.txt'))
    features,duration=native.cqt(a.audio);prob,_=model_probabilities(native,model,torch.from_numpy(features))
    labels=decoder.decode([np.maximum(p,1e-8) for p in prob],np.ones(len(features),dtype=int));chords=intervals(labels,HOP/SR,duration)
    cursor=0.
    for c in chords:
        if abs(c['start']-cursor)>.002 or c['end']<=c['start']:raise ValueError('Discontinuous prediction')
        cursor=c['end']
    if abs(cursor-duration)>.002:raise ValueError('Truncated output')
    save(a.output,dict(engine='experimental-complex-v1',method=a.method,seed=a.seed,duration=duration,chords=chords,
        checkpoint_sha256=sha(path),audio_sha256=sha(a.audio),elapsed_seconds=time.monotonic()-started,
        production_model_changed=False,quality='experimental; not a verified transcription'))
    print('Complete',duration,'seconds',len(chords),'intervals',flush=True)


if __name__=='__main__':main()
