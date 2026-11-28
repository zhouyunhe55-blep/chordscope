"""Fixed data/cache builders for the two new, explicitly experimental routes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
from .native import ROOT,Native,HOP,SR
from .next_models import SCHEMA,STEMS

OUT=ROOT/'runs/robustness/routes-v1'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def mel(audio,sr):
    if audio.ndim==2:audio=audio.mean(1)
    if sr!=SR:audio=librosa.resample(audio,orig_sr=sr,target_sr=SR)
    power=librosa.feature.melspectrogram(y=audio,sr=SR,n_fft=2048,hop_length=HOP,n_mels=128)
    return librosa.power_to_db(power,ref=np.max).astype(np.float32)


def egdb():
    source=ROOT/'datasets/robustness/egdb';rows=json.loads((source/'manifest.json').read_text())
    target=OUT/'tone-data';target.mkdir(parents=True,exist_ok=True)
    results=[]
    for i,row in enumerate(rows):
        audio=source/'subset'/row['name']
        if sha(audio)!=row['sha256']:raise ValueError('EGDB input hash changed')
        key=hashlib.sha256(row['name'].encode()).hexdigest();path=target/(key+'.npy')
        if not path.exists():
            x,sr=sf.read(audio,dtype='float32');np.save(path,mel(x,sr))
        results.append(dict(row,feature=path.name,feature_sha256=sha(path)))
        if (i+1)%20==0:print('Tone features',i+1,'/',len(rows),flush=True)
    save(target/'manifest.json',results)


def complex_views(audio,sr,separator):
    """One shared CQT tuning/kernel makes signal remix linear before magnitude."""
    from demucs.apply import apply_model
    if audio.ndim==1:audio=audio[:,None]
    x=audio.T
    if x.shape[0]==1:x=np.repeat(x,2,axis=0)
    if sr!=separator.samplerate:x=librosa.resample(x,orig_sr=sr,target_sr=separator.samplerate,axis=-1)
    wav=torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
    mean=wav.mean();scale=wav.mean(0).std()
    if scale>1e-8:
        with torch.inference_mode():
            separated=apply_model(separator,((wav-mean)/scale)[None],device='cuda',split=True,
                segment=5,shifts=0,overlap=.25,progress=False)[0].cpu()*scale
        signals=[wav.mean(0).numpy()]+[separated[separator.sources.index(s)].mean(0).numpy() for s in STEMS]
    else:signals=[wav.mean(0).numpy()]+[np.zeros(wav.shape[-1],np.float32) for _ in STEMS]
    signals=[librosa.resample(s,orig_sr=separator.samplerate,target_sr=SR) for s in signals]
    tuning=float(librosa.estimate_tuning(y=signals[0],sr=SR,bins_per_octave=36))
    cqt=np.stack([librosa.hybrid_cqt(s,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('F#0'),
         n_bins=288,bins_per_octave=36,tuning=tuning).T for s in signals]).astype(np.complex64)
    return cqt,tuning


def separator_model():
    os.environ.setdefault('TORCH_HOME',str(ROOT/'cache/torch'))
    weights=ROOT/'cache/torch/hub/checkpoints/955717e8-8726e21a.th'
    checksum=sha(weights)
    # Pin the already verified local model; never silently fetch a replacement.
    manifest=OUT/'separator.json'
    if manifest.exists() and json.loads(manifest.read_text())['sha256']!=checksum:raise ValueError('Separator changed')
    save(manifest,dict(name='htdemucs',sha256=checksum))
    from demucs.pretrained import get_model
    return get_model('htdemucs').eval(),checksum


def distractors(x,sr,seed):
    """Unpitched percussion + white noise proxy; NOT actual audience or vocals."""
    rng=np.random.default_rng(seed);n=len(x);noise=rng.standard_normal(n).astype(np.float32)
    percussion=np.zeros(n,np.float32)
    for start in np.arange(.2,n/sr,.5):
        a=int(start*sr);length=min(int(.12*sr),n-a);t=np.arange(length)/sr
        burst=rng.standard_normal(length)*np.exp(-t/.025)
        percussion[a:a+length]+=burst.astype(np.float32)
    rms=max(float(np.sqrt(np.mean(x*x))),1e-7)
    interference=(noise*.12+percussion*.65)*rms
    out=x+interference[:,None]
    return out*min(1.,.98/max(float(np.max(np.abs(out))),1e-7))


def remix():
    rows=[json.loads(s) for s in (ROOT/'runs/robustness/large-data-v1/manifest.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['source_offset_seconds']==0 and r['condition'] in ('clean','microphone')]
    target=OUT/'remix-data';target.mkdir(parents=True,exist_ok=True)
    separator,sep_hash=separator_model();native=Native(0);results=[]
    save(OUT/'protocol.json',dict(schema=SCHEMA,remix_rows=len(rows),
        remix_conditions=['clean','real_microphone_with_synthetic_percussion_noise'],
        synthetic_interference_is_not_real_live=True,split_source='large-data-v1',
        tone_source='EGDB-PG + EGDB-NDSP public subset',seed=20261129,
        epochs=8,steps_per_epoch=80,selection='validation CE on fixed first 320 frames only',
        official_Ti_hFT_reproduction=False,production_changed=False))
    for i,row in enumerate(rows):
        audio=ROOT/'runs/robustness/large-data-v1'/row['audio']
        name=row['recording_id']+'--'+row['condition'];path=target/(name+'.npz')
        identity=dict(audio_sha256=sha(audio),separator_sha256=sep_hash,schema=SCHEMA,
            synthetic_distractor_seed=row['seed'] if row['condition']=='microphone' else None)
        if not path.exists():
            x,sr=sf.read(audio,dtype='float32',always_2d=True)
            if row['condition']=='microphone':x=distractors(x,sr,row['seed'])
            z,tuning=complex_views(x,sr,separator)
            targets=native.targets(row['reference'],z.shape[1])
            np.savez_compressed(path,spectrum=z,targets=targets,tuning=tuning,identity=json.dumps(identity))
        with np.load(path) as z:
            if json.loads(str(z['identity']))!=identity:raise ValueError('Obsolete remix cache')
        results.append(dict(row,cache=path.name,identity=identity))
        if (i+1)%10==0:print('Remix cache',i+1,'/',len(rows),flush=True)
        save(target/'manifest.json',results)
    print('Remix data complete',len(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['egdb','remix']);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    egdb() if a.stage=='egdb' else remix()
