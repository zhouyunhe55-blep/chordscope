"""Explicit split loader for expanded mixtures, never silently train on test data."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .band100 import OUT
from .next_data import sha


class BandWindows(Dataset):
    def __init__(self,directory=OUT,split='train',frames=320,windows_per_track=8,seed=20261129,allow_test=False):
        self.directory=Path(directory)
        if split not in ('train','val','test') or split=='test' and not allow_test:
            raise ValueError('Test labels require explicit allow_test=True for evaluation only')
        if frames<1 or windows_per_track<1:raise ValueError('Window sizes must be positive')
        summary=json.loads((self.directory/'summary.json').read_text())
        manifest=self.directory/'manifest.json'
        if sha(manifest)!=summary['manifest_sha256']:raise ValueError('Sealed manifest changed')
        self.rows=[r for r in json.loads(manifest.read_text()) if r['split']==split]
        if not self.rows:raise ValueError('Empty split')
        self.frames,self.windows_per_track,self.seed,self.split=frames,windows_per_track,seed,split

    def __len__(self):return len(self.rows)*self.windows_per_track

    @lru_cache(maxsize=4)
    def _load(self,index):
        row=self.rows[index];path=self.directory/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Training cache changed')
        with np.load(path) as z:return {key:z[key].copy() for key in z.files}

    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        track=index//self.windows_per_track;window=index%self.windows_per_track
        data=self._load(track);length=len(data['cqt'])
        known=np.flatnonzero(data['pitch_known']&data['pitch_targets'].any(-1))
        if not len(known):raise ValueError('Track has no pitch-supervised frames')
        if self.split=='train':
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,index]))
            center=int(rng.choice(known));start=max(0,min(length-self.frames,center-self.frames//2))
        else:start=int(np.linspace(0,max(0,length-self.frames),self.windows_per_track)[window])
        result={}
        for name,value in data.items():
            a=value[start:start+self.frames]
            if len(a)<self.frames:
                pad=[(0,self.frames-len(a))]+[(0,0)]*(a.ndim-1)
                a=np.pad(a,pad,constant_values=-100 if name=='chord_targets' else 0)
            result[name]=torch.from_numpy(a.copy())
        result.update(recording_id=self.rows[track]['id'],split=self.split,start_frame=start)
        return result
