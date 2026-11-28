"""Opt-in project inference for learned remix or learned-tone frequency adaptation."""
import argparse
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
from .native import Native,HOP,SR
from .next_data import OUT,sha,save,mel,separator_model,complex_views
from .next_models import native_db
from .next_train import embed_tone
from evaluation.robustness.next_run import load_model,tone_encoder,decoder,decode
from evaluation.robustness.live_audit import intervals


def decoded_audio(audio):
    info=sf.info(audio)
    if not 0<info.duration<=1201 or not 1<=info.channels<=2:raise ValueError('Expected up to 20 minutes mono/stereo audio')
    x,sr=sf.read(audio,dtype='float32',always_2d=True)
    duration=len(x)/sr
    if not np.isfinite(x).all() or not 0<duration<=1200:raise ValueError('Invalid decoded audio')
    return x,sr,duration


def predict(audio,method):
    if method not in ('learned_remix','frequency_tone'):raise ValueError('Unknown experimental method')
    started=time.monotonic();x,sr,duration=decoded_audio(audio);native=Native(0);dec=decoder()
    gains=None
    if method=='learned_remix':
        model=load_model('remix',native);separator,_=separator_model()
        z,_=complex_views(x,sr,separator)
        with torch.no_grad():features,weights=model(torch.from_numpy(z).cuda())
        gains=weights.cpu().tolist();checkpoint=OUT/'models/remix.pt'
    else:
        model=load_model('frequency_tone',native);encoder=tone_encoder()
        embedding=embed_tone(encoder,mel(x,sr));cqt,_=native.cqt(audio)
        with torch.no_grad():features=model(torch.from_numpy(cqt).cuda(),embedding)
        checkpoint=OUT/'models/frequency_tone.pt'
    labels=decode(native,dec,features);chords=intervals(labels,HOP/SR,duration)
    return dict(engine=method,quality_status='experimental_needs_review',duration=duration,
        chords=chords,checkpoint_sha256=sha(checkpoint),encoder_sha256=native.sha256,
        elapsed_seconds=time.monotonic()-started,stem_gains=gains,
        warnings=['not_official_Ti_hFT_weights_or_full_paper_reproduction',
            'single_original_fold0_not_production_fivefold',
            'real_live_ground_truth_accuracy_not_verified'])


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--method',choices=['learned_remix','frequency_tone'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);result=predict(a.audio,a.method);save(a.output,result)
    print(a.method,'seconds',result['duration'],'chords',len(result['chords']),flush=True)
