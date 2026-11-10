"""Conservative tempo proposal and explicitly confirmed, shared bar grid."""
import asyncio
import json
import math
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import HTTPException
from pydantic import BaseModel, Field


class GridInput(BaseModel):
    bpm:float=Field(ge=30,le=300)
    numerator:int=Field(ge=2,le=12)
    denominator:int
    first_downbeat:float=Field(ge=0)


def estimate(path):
    from scipy.signal import find_peaks
    from scipy.signal import fftconvolve
    x,sr=sf.read(path,dtype='float32',always_2d=True);x=x.mean(1)
    hop=240;n=1024
    if len(x)<sr*4 or np.max(np.abs(x))<1e-6:
        return dict(status='unavailable',reason='too_short_or_silent')
    # Positive spectral flux on a 100 Hz time grid; no claim of downbeat detection.
    padded=np.pad(x,(0,n));window=np.hanning(n)
    previous=np.zeros(n//2+1);flux=[]
    for i in range(0,len(x),hop):
        spectrum=np.abs(np.fft.rfft(padded[i:i+n]*window))
        flux.append(np.maximum(spectrum-previous,0).sum());previous=spectrum
    env=np.asarray(flux);env=np.maximum(env-np.median(env),0)
    if not np.any(env):return dict(status='unavailable',reason='no_clear_pulses')
    ac=fftconvolve(env,env[::-1],mode='full')[len(env)-1:]
    lo=round(60*sr/hop/180);hi=round(60*sr/hop/60)
    lag=int(np.argmax(ac[lo:hi+1])+lo);period=lag*hop/sr
    peaks,_=find_peaks(env,distance=max(1,int(lag*.65)),prominence=float(env.max())*.08)
    phase=int(np.argmax([env[i::lag].sum() for i in range(lag)]))*hop/sr
    alignment=float(np.mean(np.abs(((peaks*hop/sr-phase+period/2)%period)-period/2)<period*.18)) if len(peaks) else 0
    score=float(np.clip(ac[lag]/(ac[0]+1e-9)*alignment,0,1))
    return dict(status='proposal',bpm=round(60/period,2),pulse_offset=round(phase,3),regularity=round(score,3),
                reason='tempo_only_meter_and_downbeat_require_confirmation',reliable=score>=.2)


def register(app):
    def resolve(asset_id):
        from . import main as m
        asset=m.row('assets',asset_id)
        with m.db() as c:
            r=c.execute('SELECT result FROM analyses WHERE asset_id=? AND status=? ORDER BY created DESC LIMIT 1',(asset_id,'succeeded')).fetchone()
        if r:
            parent=json.loads(r['result']).get('parent_asset_id')
            if parent:asset=m.row('assets',parent)
        return m,asset

    @app.get('/api/assets/{asset_id}/rhythm')
    async def get(asset_id:str):
        m,asset=resolve(asset_id);path=m.DATA/(asset['id']+'.rhythm.json')
        if path.exists():return json.loads(path.read_text(encoding='utf-8'))
        return dict(status='unconfirmed',root_asset_id=asset['id'],duration=asset['duration'])

    @app.post('/api/assets/{asset_id}/rhythm/estimate')
    async def propose(asset_id:str):
        m,asset=resolve(asset_id)
        proposal=await asyncio.to_thread(estimate,asset['path'])
        return dict(proposal,root_asset_id=asset['id'],duration=asset['duration'])

    @app.post('/api/assets/{asset_id}/rhythm')
    async def save(asset_id:str,body:GridInput):
        m,asset=resolve(asset_id)
        if body.denominator not in (4,8) or not math.isfinite(body.bpm) or not math.isfinite(body.first_downbeat) or body.first_downbeat>=asset['duration']:
            raise HTTPException(422,'invalid_meter_or_downbeat')
        result=dict(body.model_dump(),status='confirmed',source='human_confirmed_constant_tempo',root_asset_id=asset['id'],duration=asset['duration'],updated=time.time())
        path=m.DATA/(asset['id']+'.rhythm.json');tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result),encoding='utf-8');tmp.replace(path)
        return result
