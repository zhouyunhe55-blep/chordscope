"""CPU inference worker for immutable, verified lightweight artifacts."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .models import make_model
from .vocabulary import VERSION,QUALITIES
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app.acoustic import features,FEATURE_VERSION
from app.chords import validate
from app.limits import MAX_AUDIO_SECONDS

PITCHES=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
ARTIFACT_VERSION='chordscope-lightweight-v1'


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def load_artifact(directory):
    directory=Path(directory).resolve();manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('artifact_version')!=ARTIFACT_VERSION or manifest.get('feature_version')!=FEATURE_VERSION or manifest.get('vocabulary_version')!=VERSION:
        raise ValueError('Incompatible model artifact')
    if manifest.get('qualities')!=QUALITIES or manifest.get('checkpoint')!='weights.pt':raise ValueError('Incompatible model vocabulary or checkpoint path')
    if file_hash(directory/'weights.pt')!=manifest['checkpoint_sha256']:raise ValueError('Model checksum mismatch')
    feature_code=Path(__file__).resolve().parents[1]/'backend/app/acoustic.py'
    if file_hash(feature_code)!=manifest['feature_code_sha256']:raise ValueError('Feature implementation changed')
    context=manifest['context'];hidden=manifest['hidden']
    if type(context)!=int or not 0<=context<=10 or type(hidden)!=int or not 1<=hidden<=1024:raise ValueError('Invalid architecture parameters')
    weights=torch.load(directory/'weights.pt',map_location='cpu',weights_only=True)
    if not all(torch.isfinite(value).all().item() for value in weights.values()):raise ValueError('Non-finite model weights')
    model=make_model(manifest,24*(2*context+1))
    model.load_state_dict(weights,strict=True);model.eval()
    return model,manifest


def segments(labels,times,duration):
    if not labels:raise ValueError('Empty frame predictions')
    result=[];start=0.0;previous=labels[0]
    for i,label in enumerate(labels[1:],1):
        if label!=previous:
            result.append(dict(start=start,end=float(times[i]),label=previous,raw_label=previous,parse_status='supported',source='lightweight',end_source='frame_grid_100ms',needs_review=True))
            start=float(times[i]);previous=label
    result.append(dict(start=start,end=duration,label=previous,raw_label=previous,parse_status='supported',source='lightweight',end_source='frame_grid_100ms',needs_review=True))
    validate(result,duration)
    return result


def device_name():
    requested=os.getenv("CHORDSCOPE_DEVICE","cpu")
    if requested not in ("cpu","cuda","auto"):raise ValueError("Invalid CHORDSCOPE_DEVICE")
    if requested=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    return "cuda" if requested!="cpu" and torch.cuda.is_available() else "cpu"


def predict(directory,audio,batch_frames=300):
    torch.set_num_threads(2)
    model,manifest=load_artifact(directory)
    device=device_name();model=model.to(device)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    info=sf.info(str(audio))
    if info.samplerate!=24000 or info.channels!=1 or not 0<info.duration<=MAX_AUDIO_SECONDS:raise ValueError(f'Expected mono 24 kHz audio, at most {MAX_AUDIO_SECONDS:g} seconds')
    if device=='cuda':
        from .gpu_features import features as extract
    else:extract=features
    x,t,duration=extract(audio);context=manifest['context']
    if type(batch_frames)!=int or batch_frames<1:raise ValueError('Invalid inference batch size')
    padded=np.pad(x,((context,context),(0,0)),mode='edge') if context else x
    roots=[];qualities=[];confidences=[]
    # Global features/context preserve FFT windows and model context across batches.
    # Only the outer song edges are padded; no artificial 30-second boundaries.
    with torch.inference_mode():
        for start in range(0,len(x),batch_frames):
            end=min(start+batch_frames,len(x))
            batch=np.concatenate([padded[start+i:end+i] for i in range(2*context+1)],axis=1) if context else x[start:end]
            r,q=model(torch.from_numpy(batch.astype(np.float32)).to(device))
            roots.extend(r.argmax(1).tolist());qualities.extend(q.argmax(1).tolist())
            confidences.extend((r.softmax(1).max(1).values*q.softmax(1).max(1).values).tolist())
    labels=['N' if root==12 or not np.any(x[i]) else PITCHES[root]+':'+QUALITIES[quality] for i,(root,quality) in enumerate(zip(roots,qualities))]
    chords=segments(labels,t,duration)
    for chord in chords:
        scores=np.asarray(confidences)[(t>=chord["start"])&(t<chord["end"])]
        chord["confidence"]=float(scores.mean()) if len(scores) else 0.0
    return dict(schema_version='1.0',engine='lightweight',duration=duration,quality_status='needs_review',
                device=device,gpu_name=torch.cuda.get_device_name() if device=='cuda' else None,peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2,2) if device=='cuda' else 0,
                model_id=manifest['model_id'],checkpoint_sha256=manifest['checkpoint_sha256'],training_signature=manifest['training_signature'],
                parser_version='lightweight-frame-v1',feature_version=FEATURE_VERSION,
                warnings=['independent_test_not_evaluated','root_family_vocabulary_only','bass_and_extensions_not_predicted','frame_grid_100ms'],
                chords=chords,raw_text='\n'.join(f"[{c['start']:.3f}s] {c['label']}" for c in chords))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--audio',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:
        torch.set_num_threads(2);_,m=load_artifact(a.artifact)
        device=device_name()
        print(json.dumps(dict(ready=True,device=device,gpu_name=torch.cuda.get_device_name() if device=='cuda' else None,model_id=m['model_id'],checkpoint_sha256=m['checkpoint_sha256'])))
    else:
        if not a.audio:p.error('--audio is required unless --check is given')
        print(json.dumps(predict(a.artifact,a.audio),allow_nan=False))

if __name__=='__main__':main()
