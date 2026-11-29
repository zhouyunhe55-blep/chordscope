"""Train all preregistered seeds before opening held-out player test caches."""
import copy
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .native import Native,ROOT
from .paired_model import PairedChordModel,paired_invariance
from .paired_data import OUT,DATA,PROTOCOL,MODELS
from .models import supervised
from .next_data import save,sha


def main():
    torch.set_num_threads(4)
    directory=DATA;manifest=directory/'manifest.json'
    rows=json.loads(manifest.read_text());protocol=json.loads(PROTOCOL.read_text())
    output=MODELS;output.mkdir(exist_ok=True)
    if (output/'complete.json').exists():raise ValueError('Paired experiment already completed')
    selected=[r for r in rows if r['split'] in ('train','val')]
    if any(r['player']=='P2' for r in selected):raise ValueError('Held-out player leaked into training')
    data={}
    for row in selected:
        path=directory/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Paired data changed')
        with np.load(path) as z:
            data[row['id']]={key:torch.from_numpy(z[key].copy()) for key in
                ('cqt','targets','pitch','known','boundary','boundary_known')}
    old_manifest=ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'
    old=[json.loads(s) for s in old_manifest.read_text().splitlines()]
    old=[r for r in old if r['split']=='train' and r['condition']=='clean']
    replay={}
    for row in old:
        with np.load(old_manifest.parent/row['cache']) as z:
            replay[row['cache']]=(torch.from_numpy(z['cqt'].copy()),torch.from_numpy(z['targets'].copy()))
    native=Native(0);reports=[]
    # Selection rule and hyperparameters are stored before the first optimizer step.
    save(OUT/'training-protocol-v3.json',dict(seeds=protocol['seeds'],epochs=8,steps_per_epoch=80,
        methods=['supervised_pair','pair_invariant'],trainable='first two Conformer layers, original head, pitch/boundary auxiliaries',
        replay_loss_weight=.5,replay_every_steps=2,mean_replay_weight=.25,
        pitch_loss_weight=.2,boundary_loss_weight=.05,
        invariance_loss_weight=.15,selection='validation chord CE at six fixed 320-frame windows per file and all four views',
        soft_boundary_decoding='fixed 30*(1-0.5*boundary_score) transition cost; no test tuning',
        paired_manifest_sha256=sha(manifest),test_targets_loaded=False,
        replay='only original train split clean GuitarSet; no previous adapted weights'))
    candidates=[r for r in selected if r['split']=='train'];validation=[r for r in selected if r['split']=='val']
    for seed in protocol['seeds']:
        for method in ['supervised_pair','pair_invariant']:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=PairedChordModel(native.net.chordfor).cuda()
            aux=[p for name,p in model.named_parameters() if p.requires_grad and not name.startswith('encoder.conformer_layers.')]
            early=[p for layer in model.encoder.conformer_layers[:2] for p in layer.parameters()]
            optimizer=torch.optim.AdamW([dict(params=early,lr=3e-5),dict(params=aux,lr=1e-4)],weight_decay=.01)
            def validate():
                model.eval();losses=[]
                with torch.no_grad():
                    for row in validation:
                        item=data[row['id']];length=item['cqt'].shape[1]
                        for start in np.linspace(0,max(0,length-320),6,dtype=int):
                            end=min(length,start+320);target=item['targets'][start:end].cuda()
                            for view in range(item['cqt'].shape[0]):
                                result=model(item['cqt'][view,start:end].cuda())
                                losses.append(float(supervised(result['logits'],target)))
                return float(np.mean(losses))
            best=validate();best_epoch=0;state=copy.deepcopy(model.state_dict())
            history=[dict(epoch=0,validation_loss=best)];started=time.monotonic()
            for epoch in range(1,9):
                model.train();values=[]
                for step in range(80):
                    row=random.choice(candidates);item=data[row['id']];length=item['cqt'].shape[1]
                    valid=torch.where(item['known'])[0].tolist()
                    middle=random.choice(valid);start=max(0,min(length-192,middle-96));end=min(length,start+192)
                    left=max(0,start-64);right=min(length,end+64);core=slice(start-left,end-left)
                    wet=random.randrange(1,item['cqt'].shape[0])
                    a=model(item['cqt'][0,left:right].cuda());b=model(item['cqt'][wet,left:right].cuda())
                    target=item['targets'][start:end].cuda();known=item['known'][start:end].cuda()
                    loss=.5*(supervised(a['logits'][core],target)+supervised(b['logits'][core],target))
                    pitch_target=item['pitch'][start:end].cuda()
                    if known.any():
                        loss+=.1*sum(F.binary_cross_entropy_with_logits(o['pitch'][core][known],pitch_target[known],
                            pos_weight=torch.full((12,),4.,device='cuda')) for o in (a,b))
                    valid_boundary=item['boundary_known'][start:end].cuda()
                    if valid_boundary.any():
                        change=item['boundary'][start:end].cuda()
                        loss+=.025*sum(F.binary_cross_entropy_with_logits(o['boundary'][core][valid_boundary],
                            change[valid_boundary],pos_weight=torch.tensor(15.,device='cuda')) for o in (a,b))
                    if method=='pair_invariant':loss+=.15*paired_invariance(a['harmony'][core],b['harmony'][core],known)
                    if step%2==0:
                        xr,yr=random.choice(list(replay.values()));n=len(xr)
                        at=random.randrange(max(1,n-192+1));stop=min(n,at+192)
                        loss+=.5*supervised(model(xr[at:stop].cuda())['logits'],yr[at:stop].cuda())
                    if not torch.isfinite(loss):raise ValueError('Non-finite paired loss')
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
                    values.append(float(loss.detach()))
                score=validate()
                if score<best:best,best_epoch,state=score,epoch,copy.deepcopy(model.state_dict())
                history.append(dict(epoch=epoch,training_loss=float(np.mean(values)),validation_loss=score))
                print(seed,method,history[-1],flush=True)
            target_dir=output/str(seed);target_dir.mkdir(exist_ok=True)
            path=target_dir/(method+'.pt')
            torch.save(dict(state=state,encoder_sha256=native.sha256,manifest_sha256=sha(manifest),
                method=method,seed=seed,best_epoch=best_epoch,status='experimental_not_promoted'),path)
            report=dict(seed=seed,method=method,best_epoch=best_epoch,history=history,steps=640,
                elapsed_seconds=time.monotonic()-started,checkpoint_sha256=sha(path),
                test_targets_loaded=False,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            save(target_dir/(method+'-training.json'),report)
            reports.append(dict(seed=seed,method=method,checkpoint=path.relative_to(output).as_posix(),
                sha256=sha(path),best_epoch=best_epoch))
            del model,optimizer,state;torch.cuda.empty_cache()
    save(output/'complete.json',dict(runs=reports,total_steps=3840,manifest_sha256=sha(manifest),
        test_targets_loaded=False,production_changed=False))


if __name__=='__main__':main()
