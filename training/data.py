"""Unified frame loader with content-keyed feature cache and supervision masks."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from collections import defaultdict
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from .adapters import SCHEMA,digest
from .vocabulary import VERSION,IGNORE
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app.acoustic import features,FEATURE_VERSION


def targets(intervals,times):
    root=np.full(len(times),IGNORE,dtype=np.int64);quality=root.copy()
    for interval in intervals:
        use=(times>=interval['start']) & (times<interval['end'])
        root[use]=interval['root_target'];quality[use]=interval['quality_target']
    return root,quality


def select_records(rows,limit):
    if not limit:return rows
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:groups[row['dataset']][row['style']].append(row)
    selected=[]
    for dataset,styles in sorted(groups.items()):
        queues={s:sorted(items,key=lambda x:x['recording_id']) for s,items in styles.items()}
        count=0
        while count<limit and any(queues.values()):
            for style in sorted(queues):
                if queues[style] and count<limit:selected.append(queues[style].pop(0));count+=1
    return selected


class UnifiedFrames(Dataset):
    def __init__(self,manifest,data_root,cache,ffmpeg,context=2,max_recordings=0,max_chunks=0):
        if context<0 or max_recordings<0 or max_chunks<0:raise ValueError('Negative dataset limit')
        self.manifest=Path(manifest);self.fingerprint=digest(self.manifest)
        root=Path(data_root).resolve();cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
        rows=[json.loads(s) for s in self.manifest.read_text().splitlines() if s.strip()]
        self.records=select_records(rows,max_recordings);self.used_records=[]
        xs=[];ys=[];qs=[];sources=[];self.styles=[];self.datasets=[]
        for ri,row in enumerate(self.records):
            if row['schema_version']!=SCHEMA or row['vocabulary_version']!=VERSION or not row['training_ready'] or row['issues']:
                raise ValueError('Incompatible or quarantined record')
            audio=(root/row['audio']).resolve()
            if not audio.is_relative_to(root):raise ValueError('Audio escapes data root')
            if digest(audio)!=row['audio_sha256']:raise ValueError('Audio hash mismatch: '+str(audio))
            n=math.ceil(row['duration']/30)
            if max_chunks:n=min(n,max_chunks)
            used=False
            for chunk in range(n):
                start=chunk*30;end=min(start+30,row['duration'])
                if end-start<1:continue
                identity=dict(feature_version=FEATURE_VERSION,vocabulary_version=VERSION,audio_sha256=row['audio_sha256'],
                              interval_sha256=hashlib.sha256(json.dumps(row['intervals'],sort_keys=True).encode()).hexdigest(),start=start,end=end)
                key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
                path=cache/(key+'.npz')
                if not path.exists():
                    with tempfile.TemporaryDirectory() as tmp:
                        wav=Path(tmp)/'clip.wav'
                        subprocess.run([str(ffmpeg),'-nostdin','-v','error','-ss',str(start),'-i',str(audio),'-t',str(end-start),'-ac','1','-ar','24000','-c:a','pcm_s16le',str(wav)],check=True,timeout=60,capture_output=True)
                        x,t,duration=features(wav)
                        if abs(duration-(end-start))>.05:raise ValueError('Decoded duration mismatch')
                        y,q=targets(row['intervals'],t+start)
                        temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,x=x,root=y,quality=q);temp.replace(path)
                with np.load(path,allow_pickle=False) as data:
                    x=data['x'].copy();y=data['root'].copy();q=data['quality'].copy()
                if x.ndim!=2 or x.shape[1]!=24 or len(x)!=len(y) or len(y)!=len(q) or not np.isfinite(x).all():raise ValueError('Invalid feature cache')
                if context:
                    padded=np.pad(x,((context,context),(0,0)),mode='edge')
                    x=np.concatenate([padded[i:i+len(x)] for i in range(2*context+1)],axis=1)
                keep=(y!=IGNORE)|(q!=IGNORE)
                if not keep.any():continue
                xs.append(x[keep]);ys.append(y[keep]);qs.append(q[keep]);sources.extend([ri]*int(keep.sum()));used=True
            self.styles.append(row['style']);self.datasets.append(row['dataset'])
            if used:self.used_records.append(dict(dataset=row['dataset'],recording_id=row['recording_id'],group_id=row['group_id'],style=row['style'],split=row['split']))
        if not xs:raise ValueError('No supervised frames in '+str(manifest))
        self.x=torch.from_numpy(np.concatenate(xs).astype(np.float32));self.y=torch.from_numpy(np.concatenate(ys));self.q=torch.from_numpy(np.concatenate(qs));self.source=torch.tensor(sources,dtype=torch.long)
    def __len__(self):return len(self.y)
    def __getitem__(self,index):return self.x[index],self.y[index],self.q[index],self.source[index]
