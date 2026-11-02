"""CPU spectral-chroma evidence for human review (not CQT or ground truth)."""
from pathlib import Path
import numpy as np
import soundfile as sf

FEATURE_VERSION='fft-chroma-bass-v1'
HOP_SECONDS=.1

def features(path):
    audio,sr=sf.read(path,dtype='float32',always_2d=True);audio=audio.mean(axis=1)
    if sr!=24000: raise ValueError('Expected 24 kHz WAV; preprocess with FFmpeg first.')
    duration=len(audio)/sr
    if duration<=0:raise ValueError('Empty audio.')
    nfft=8192;hop=2400
    freq=np.fft.rfftfreq(nfft,1/sr);valid=(freq>=40)&(freq<=5000)
    bins=np.flatnonzero(valid);pc=np.round(69+12*np.log2(freq[valid]/440)).astype(int)%12
    low=freq[valid]<300
    padded=np.pad(audio,(nfft//2,nfft//2));window=np.hanning(nfft)
    rows=[]
    for start in range(0,len(audio),hop):
        spectrum=np.abs(np.fft.rfft(padded[start:start+nfft]*window))[bins]
        chroma=np.bincount(pc,weights=spectrum,minlength=12)
        bass=np.bincount(pc[low],weights=spectrum[low],minlength=12)
        rows.append(np.r_[chroma/(chroma.sum()+1e-8),bass/(bass.sum()+1e-8)])
    return np.asarray(rows,dtype=np.float32),np.arange(len(rows))*HOP_SECONDS,duration
