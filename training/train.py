"""Reproducible root/family MLP baseline, with validation-only selection and resume."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import math
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import UnifiedFrames
from .vocabulary import QUALITIES,IGNORE,VERSION
from .adapters import write,digest


class ChordMLP(nn.Module):
    def __init__(self,input_size,hidden=96):
        super().__init__();self.body=nn.Sequential(nn.Linear(input_size,hidden),nn.ReLU(),nn.Dropout(.1),nn.Linear(hidden,hidden),nn.ReLU())
        self.root=nn.Linear(hidden,13);self.quality=nn.Linear(hidden,len(QUALITIES))
    def forward(self,x):
        z=self.body(x);return self.root(z),self.quality(z)


def run_epoch(model,loader,device,optimizer=None):
    model.train(optimizer is not None)
    totals=defaultdict(float);groups=defaultdict(lambda:defaultdict(float))
    for x,y,q,source in loader:
        x,y,q=x.to(device),y.to(device),q.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            roots,qualities=model(x)
            rm=y!=IGNORE;qm=q!=IGNORE
            rl=nn.functional.cross_entropy(roots,y,ignore_index=IGNORE,reduction='none')
            ql=nn.functional.cross_entropy(qualities,q,ignore_index=IGNORE,reduction='none')
            loss=rl.sum()/rm.sum().clamp_min(1)+ql.sum()/qm.sum().clamp_min(1)
            if optimizer:
                optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        totals['root_loss']+=rl.sum().item();totals['quality_loss']+=ql.sum().item();totals['root_frames']+=rm.sum().item();totals['quality_frames']+=qm.sum().item()
        rp=roots.argmax(1);qp=qualities.argmax(1)
        totals['root_correct']+=((rp==y)&rm).sum().item();totals['quality_correct']+=((qp==q)&qm).sum().item()
        for sid in source.unique().tolist():
            mask=source==sid;mask=mask.to(device)
            row=loader.dataset.records[sid]
            key=row['dataset']+'|'+row['style'];g=groups[key]
            g['root_frames']+=(rm&mask).sum().item();g['quality_frames']+=(qm&mask).sum().item()
            g['root_correct']+=((rp==y)&rm&mask).sum().item();g['quality_correct']+=((qp==q)&qm&mask).sum().item()
    def summarize(t):
        return dict(root_frames=int(t['root_frames']),quality_frames=int(t['quality_frames']),
                    root_accuracy=t['root_correct']/t['root_frames'] if t['root_frames'] else None,
                    family_accuracy=t['quality_correct']/t['quality_frames'] if t['quality_frames'] else None)
    result=summarize(totals)
    result['loss']=totals['root_loss']/max(1,totals['root_frames'])+totals['quality_loss']/max(1,totals['quality_frames'])
    result['by_source_style']={k:summarize(v) for k,v in groups.items()}
    return result


def atomic_save(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def train(args):
    if args.epochs<1 or args.batch_size<1 or args.patience<1:raise ValueError('Training sizes must be positive')
    if not math.isfinite(args.lr) or args.lr<=0:raise ValueError('Learning rate must be finite and positive')
    torch.set_num_threads(2)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; use --device cpu')
    output=args.output.resolve()
    if (output/'last.pt').exists() and not args.resume:raise ValueError('Checkpoint exists; use --resume or a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((args.data/'metadata.json').read_text())
    root=Path(args.data_root or metadata['data_root'])
    trainset=UnifiedFrames(args.data/'train.jsonl',root,args.cache,args.ffmpeg,args.context,args.max_recordings_per_dataset,args.max_chunks_per_record)
    valset=UnifiedFrames(args.data/'val.jsonl',root,args.cache,args.ffmpeg,args.context,args.max_recordings_per_dataset,args.max_chunks_per_record)
    if {x['group_id'] for x in trainset.used_records}&{x['group_id'] for x in valset.used_records}:raise ValueError('Training/validation group overlap')
    config=dict(vocabulary_version=VERSION,feature_version='fft-chroma-bass-v1',architecture='context-mlp-v1',hidden=96,context=args.context,
                seed=args.seed,batch_size=args.batch_size,learning_rate=args.lr,max_recordings_per_dataset=args.max_recordings_per_dataset,
                max_chunks_per_record=args.max_chunks_per_record,train_sha256=trainset.fingerprint,val_sha256=valset.fingerprint,
                data_metadata_sha256=digest(args.data/'metadata.json'),qualities=QUALITIES,device=str(device),
                implementation_sha256=hashlib.sha256(b''.join((Path(__file__).parent/name).read_bytes() for name in ['vocabulary.py','data.py','train.py'])).hexdigest())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    generator=torch.Generator().manual_seed(args.seed)
    trainloader=DataLoader(trainset,batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0)
    valloader=DataLoader(valset,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=ChordMLP(trainset.x.shape[1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    start=0;best=float('inf');bad=0;history=[]
    if args.resume:
        state=torch.load(output/'last.pt',map_location=device,weights_only=True)
        if state['signature']!=signature:raise ValueError('Resume data/config/code fingerprint mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['epoch'];best=state['best'];bad=state['bad'];history=state['history']
        torch.set_rng_state(state['rng'].cpu());generator.set_state(state['loader_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    write(output/'run.json',dict(config,signature=signature,train_records=trainset.used_records,val_records=valset.used_records,
                               train_frames=len(trainset),val_frames=len(valset),test_evaluated=False,
                               purpose='engineering smoke test' if args.max_recordings_per_dataset or args.max_chunks_per_record else 'source-supervised baseline',
                               note='No MOSS pseudo-labels. Frame metrics are not formal transcription benchmark scores.'))
    started=time.monotonic()
    for epoch in range(start,args.epochs):
        tm=run_epoch(model,trainloader,device,optimizer);vm=run_epoch(model,valloader,device)
        improved=vm['loss']<best
        if improved:best=vm['loss'];bad=0
        else:bad+=1
        row=dict(epoch=epoch+1,train=tm,validation=vm);history.append(row)
        state=dict(signature=signature,config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,best=best,bad=bad,
                   history=history,rng=torch.get_rng_state(),loader_rng=generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        atomic_save(output/'last.pt',state)
        if improved:atomic_save(output/'best.pt',state)
        write(output/'history.json',history)
        print(json.dumps(row),flush=True)
        if bad>=args.patience:break
    report=dict(epochs_completed=history[-1]['epoch'] if history else start,best_validation_loss=best,train_frames=len(trainset),val_frames=len(valset),
                elapsed_seconds=time.monotonic()-started,device=str(device),test_evaluated=False,signature=signature,
                best_checkpoint=str(output/'best.pt'),last_checkpoint=str(output/'last.pt'))
    write(output/'summary.json',report);print(json.dumps(report),flush=True);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--data-root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--ffmpeg',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=256);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--context',type=int,default=2);p.add_argument('--seed',type=int,default=1738);p.add_argument('--patience',type=int,default=5)
    p.add_argument('--max-recordings-per-dataset',type=int,default=0);p.add_argument('--max-chunks-per-record',type=int,default=0);p.add_argument('--resume',action='store_true')
    train(p.parse_args())

if __name__=='__main__':main()
