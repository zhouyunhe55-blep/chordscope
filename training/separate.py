"""Isolated CUDA separation and per-stem chord analysis worker."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch


def separate(source,output,artifact):
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: install the pinned GPU requirements')
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio.functional as AF
    if os.getenv('ANALYSIS_ENGINE')=='chordformer':
        from .chordformer import predict
    else:
        from .predict import predict
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    model=get_model('htdemucs').eval()
    x,sr=sf.read(source,dtype='float32',always_2d=True)
    wav=torch.from_numpy(x.T.copy())
    if wav.shape[0]==1:wav=wav.repeat(2,1)
    if sr!=model.samplerate:wav=AF.resample(wav,sr,model.samplerate)
    sr=model.samplerate;ref=wav.mean(0);scale=ref.std()
    if scale<1e-8:
        vocals=torch.zeros_like(wav);instrumental=wav
    else:
        with torch.inference_mode():
            sources=apply_model(model,((wav-ref.mean())/scale)[None],device='cuda',split=True,segment=5,shifts=1,overlap=.25,progress=False)[0]
        sources=sources.cpu()*scale+ref.mean()
        vocals=sources[model.sources.index('vocals')]
        instrumental=sum(sources[i] for i,name in enumerate(model.sources) if name!='vocals')
    separation_peak=torch.cuda.max_memory_allocated()/1024**2
    del model
    torch.cuda.empty_cache()
    tracks={}
    os.environ['CHORDSCOPE_DEVICE']='cuda'
    for name,tensor in [('vocals',vocals),('instrumental',instrumental)]:
        if tensor.shape[-1]!=wav.shape[-1]:raise RuntimeError('separation_duration_mismatch')
        stereo=output/(name+'.wav');mono=output/(name+'.analysis.wav')
        sf.write(stereo,tensor.T.numpy(),sr,subtype='FLOAT')
        resampled=AF.resample(tensor.mean(0).to('cuda'),sr,24000).cpu().numpy()
        sf.write(mono,resampled,24000,subtype='FLOAT')
        result=predict(artifact,mono)
        result['source_track']=name
        result['warnings']+=['separation_artifacts_possible','vocal_harmony_ambiguous'] if name=='vocals' else ['separation_artifacts_possible']
        tracks[name]=dict(audio=str(stereo.resolve()),analysis_audio=str(mono.resolve()),result=result)
    return dict(model='htdemucs',device='cuda',gpu_name=torch.cuda.get_device_name(),segment_seconds=5,
                peak_gpu_mb=round(separation_peak,2),elapsed_seconds=round(time.monotonic()-started,2),tracks=tracks)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--artifact',required=True)
    a=p.parse_args();print(json.dumps(separate(a.source,a.output,a.artifact),allow_nan=False))
