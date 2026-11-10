"""CUDA FFT implementation of fft-chroma-bass-v1; bounded frame batches."""
import numpy as np
import soundfile as sf
import torch


def features(path):
    audio,sr=sf.read(path,dtype='float32',always_2d=True)
    audio=audio.mean(axis=1)
    if sr!=24000 or not len(audio):raise ValueError('Expected nonempty 24 kHz WAV')
    nfft=8192;hop=2400
    freq=np.fft.rfftfreq(nfft,1/sr);valid=(freq>=40)&(freq<=5000)
    bins=torch.tensor(np.flatnonzero(valid),device='cuda')
    pc=torch.tensor(np.round(69+12*np.log2(freq[valid]/440)).astype(np.int64)%12,device='cuda')
    low=torch.tensor(freq[valid]<300,device='cuda')
    window=torch.hann_window(nfft,periodic=False,device='cuda',dtype=torch.float64)
    padded=np.pad(audio,(nfft//2,nfft//2));rows=[]
    for first in range(0,len(audio),hop*128):
        count=min(128,(len(audio)-first+hop-1)//hop)
        chunk=torch.as_tensor(padded[first:first+(count-1)*hop+nfft],device='cuda',dtype=torch.float64)
        spec=torch.fft.rfft(chunk.unfold(0,nfft,hop)*window).abs()[:,bins]
        chroma=torch.zeros((count,12),device='cuda',dtype=torch.float64)
        bass=torch.zeros_like(chroma)
        chroma.scatter_add_(1,pc.expand(count,-1),spec)
        bass.scatter_add_(1,pc[low].expand(count,-1),spec[:,low])
        result=torch.cat((chroma/(chroma.sum(1,keepdim=True)+1e-8),bass/(bass.sum(1,keepdim=True)+1e-8)),1)
        rows.append(result.float().cpu().numpy())
    x=np.concatenate(rows)
    return x,np.arange(len(x))*.1,len(audio)/sr
