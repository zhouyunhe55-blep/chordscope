"""ChordFormer five-fold CUDA ensemble with global CQT/HMM and bounded attention."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
import torch

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'vendor/ChordFormer'
NAMES=[f'chordformer_head16(1.0,1.0)_s{i}.best' for i in range(5)]


def check():
    if not torch.cuda.is_available():raise RuntimeError('ChordFormer requires CUDA')
    hashes={}
    expected=json.loads((VENDOR/"cache_data/checksums.json").read_text())
    for name in NAMES:
        path=VENDOR/'cache_data'/(name+'.sdict')
        if not path.is_file():raise RuntimeError('Missing ChordFormer checkpoint: '+path.name)
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path.name]!=expected[path.name]:raise RuntimeError('Checkpoint checksum mismatch: '+path.name)
    return dict(ready=True,engine='chordformer',device='cuda',gpu_name=torch.cuda.get_device_name(),model_id='chordformer-fivefold',checkpoint_hashes=hashes)


def predict(directory,audio):
    provenance=check();audio=Path(audio).resolve();duration=sf.info(audio).duration
    torch.set_num_threads(4)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    sys.path.insert(0,str(VENDOR));old=os.getcwd();os.chdir(VENDOR)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from confor_head16 import ChordNet
            from mir.nn.train import NetworkInterface
            from extractors.cqt import CQTV2
            from mir import io,DataEntry
            from extractors.xhmm_ismir import XHMMDecoder
            entry=DataEntry();entry.prop.set('sr',22050);entry.prop.set('hop_length',512)
            entry.append_file(str(audio),io.MusicIO,'music');entry.append_extractor(CQTV2,'cqt')
            x=entry.cqt;total=len(x);sums=None
            for name in NAMES:
                net=NetworkInterface(ChordNet(None),name,load_checkpoint=False)
                parts=[[] for _ in range(6)]
                for start in range(0,total,1200):
                    end=min(total,start+1200);left=max(0,start-100);right=min(total,end+100)
                    outputs=net.inference(x[left:right])
                    for i,values in enumerate(outputs):parts[i].append(values[start-left:end-left])
                arrays=[np.concatenate(p,axis=0) for p in parts]
                if sums is None:sums=arrays
                else:
                    for i in range(6):sums[i]+=arrays[i]
                del net;torch.cuda.empty_cache()
            probs=[a/5 for a in sums]
            decoder=XHMMDecoder(template_file='data/full_chord_list.txt')
            lab=decoder.decode_to_chordlab(entry,probs,False)
    finally:os.chdir(old)
    chords=[]
    for start,end,label in lab:
        start=max(0,float(start));end=min(duration,float(end))
        if end<=start:continue
        chords.append(dict(start=start,end=end,label=label,raw_label=label,parse_status='supported',source='chordformer',end_source='cqt_hmm',needs_review=True))
    if not chords:raise RuntimeError('ChordFormer produced no intervals')
    chords[0]['start']=0.;chords[-1]['end']=duration
    return dict(schema_version='1.0',engine='chordformer',duration=duration,quality_status='needs_review',
                **{k:v for k,v in provenance.items() if k not in ('ready','engine')},
                feature_version='chordformer-cqt288-db',parser_version='chordformer-harte-v1',
                elapsed_seconds=round(time.monotonic()-started,2),peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2,2),
                warnings=['accuracy_not_evaluated_on_user_recording','bounded_attention_1200_context100','generated_voicings_not_performed_notes'],
                chords=chords,raw_text='\n'.join(f'{c["start"]:.6f} {c["end"]:.6f} {c["label"]}' for c in chords))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--audio');p.add_argument('--artifact');a=p.parse_args()
    print(json.dumps(check() if a.check else predict(a.artifact,a.audio),allow_nan=False))
