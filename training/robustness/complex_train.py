"""Three matched-budget complex-chord experiments, three preregistered seeds."""
from collections import defaultdict
import copy
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .native import ROOT,Native,SIZES
from .models import supervised
from .paired_model import PairedChordModel
from .complex_catalog import OUT,FAMILIES
from .complex_data import DATA
from .next_data import save,sha

MODELS=OUT/'models'
METHODS=['uniform','balanced','extension_presence']
SEEDS=[20261129,20261130,20261131]


def presence_loss(logits,targets):
    values=[]
    for k,part in enumerate(logits.split(SIZES,-1)):
        if k<2:continue
        use=targets[:,k]>=0
        if use.any():
            odds=torch.logsumexp(part[use,1:],-1)-part[use,0]
            values.append(F.binary_cross_entropy_with_logits(odds,(targets[use,k]>0).float(),
                pos_weight=torch.tensor(2.,device=logits.device)))
    return torch.stack(values).mean() if values else logits.sum()*0


def load_pools(native):
    pools={s:{k:[] for k in ['synth','band','guitar','pair']} for s in ['train','val']}
    synth=json.loads((DATA/'manifest.json').read_text())
    band_dir=ROOT/'runs/robustness/band100-v2';band=json.loads((band_dir/'manifest.json').read_text())
    guitar_dir=ROOT/'runs/robustness/large-cache-v1'
    guitar=[json.loads(s) for s in (guitar_dir/'manifest.jsonl').read_text().splitlines()]
    pair_dir=ROOT/'runs/robustness/breakthrough-v1/paired-data-v3';pair=json.loads((pair_dir/'manifest.json').read_text())
    families={}
    for q in FAMILIES:
        a=native.chord('C:'+q).to_numpy();families[((int(a[0])-1)//12,*map(int,a[2:]))]=q
    def add(source,row,path,keys):
        if row['split'] not in pools:return
        expected=row.get('cache_sha256')
        if expected and sha(path)!=expected:raise ValueError('Source cache changed')
        with np.load(path) as z:item={dst:torch.from_numpy(z[src].copy()) for dst,src in keys.items()}
        if item['cqt'].ndim==2:item['cqt']=item['cqt'][None]
        n=item['cqt'].shape[1]
        if 'pitch' not in item:item['pitch']=torch.zeros(n,12);item['known']=torch.zeros(n,dtype=torch.bool)
        eligible=item['known']|(item['targets']>=0).any(-1)
        item['eligible']=torch.where(eligible)[0].numpy();groups=defaultdict(list)
        y=item['targets'].numpy()
        for t in item['eligible']:
            a=y[t];key=((int(a[0])-1)//12,*map(int,a[2:])) if a[0]>0 else None
            group=families.get(key,'other')
            if source=='synth' and int(item['regions'][t])==1:group=row['family']
            groups[group].append(int(t))
        item['groups']={k:np.asarray(v) for k,v in groups.items()}
        if len(item['eligible']):pools[row['split']][source].append(item)
    for row in synth:add('synth',row,DATA/row['cache'],dict(cqt='cqt',targets='targets',pitch='pitch',known='known',regions='regions'))
    for row in band:add('band',row,band_dir/row['cache'],dict(cqt='cqt',targets='chord_targets',pitch='pitch_targets',known='pitch_known'))
    for row in guitar:
        if row['condition']=='clean':add('guitar',row,guitar_dir/row['cache'],dict(cqt='cqt',targets='targets'))
    for row in pair:add('pair',row,pair_dir/row['cache'],dict(cqt='cqt',targets='targets',pitch='pitch',known='known'))
    return pools


def main():
    MODELS.mkdir(exist_ok=True)
    if (MODELS/'complete.json').exists():raise ValueError('Complex experiment already completed')
    native=Native(0)
    protocol=dict(methods=METHODS,seeds=SEEDS,epochs=6,steps_per_epoch=80,
        source_cycle=['synth','synth','band','synth','guitar','synth','pair','band'],
        initialized_from='original fold0, not previously adapted models',encoder_sha256=native.sha256,
        synth_manifest_sha256=sha(DATA/'manifest.json'),
        band_manifest_sha256=sha(ROOT/'runs/robustness/band100-v2/manifest.json'),
        pitch_bce_weight=.1,presence_loss_weight=.3,presence_positive_weight=2.,
        sampling='uniform file/frame versus uniform available family then file/frame, within same source cycle',
        validation='0.7 synth +0.1 each band/guitar/pair; mean chord CE, fixed central eligible192-frame window, all views',
        selection='minimum validation CE, epoch0 eligible',test_caches_loaded=False,
        learning_rates=dict(early_encoder=3e-5,output_and_auxiliary=1e-4),clip_grad_norm=2.,
        acceptance_targets=dict(complex_accuracy_gain_pp=8,triad_downgrade_reduction_pp=8,max_simple_regression_pp=1),
        production_model_changed=False)
    pp=OUT/'training-protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Training protocol changed')
    save(pp,protocol);pools=load_pools(native)
    balanced={}
    for source,items in pools['train'].items():
        groups=defaultdict(list)
        for item in items:
            for q in item['groups']:groups[q].append(item)
        balanced[source]=groups
    reports=[]
    for seed in SEEDS:
        for method in METHODS:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=PairedChordModel(native.net.chordfor).cuda()
            early=[p for layer in model.encoder.conformer_layers[:2] for p in layer.parameters()]
            rest=[p for name,p in model.named_parameters() if p.requires_grad and not name.startswith('encoder.conformer_layers.')]
            optimizer=torch.optim.AdamW([dict(params=early,lr=3e-5),dict(params=rest,lr=1e-4)],weight_decay=.01)
            def validate():
                model.eval();totals={}
                with torch.no_grad():
                    for source,items in pools['val'].items():
                        values=[]
                        for item in items:
                            valid=torch.where((item['targets']>=0).any(-1))[0]
                            if not len(valid):continue
                            n=item['cqt'].shape[1];start=max(0,min(n-192,int(valid[len(valid)//2])-96));end=min(n,start+192)
                            for view in item['cqt']:
                                values.append(float(supervised(model(view[start:end].cuda())['logits'],item['targets'][start:end].cuda())))
                        totals[source]=float(np.mean(values))
                return .7*totals['synth']+.1*sum(totals[k] for k in ['band','guitar','pair'])
            best=validate();epoch_best=0;state=copy.deepcopy(model.state_dict());history=[dict(epoch=0,validation_loss=best)]
            started=time.monotonic()
            for epoch in range(1,7):
                model.train();losses=[]
                for step in range(80):
                    source=protocol['source_cycle'][step%8]
                    if method=='uniform':
                        item=random.choice(pools['train'][source]);center=int(random.choice(item['eligible']))
                    else:
                        q=random.choice(sorted(balanced[source]));item=random.choice(balanced[source][q]);center=int(random.choice(item['groups'][q]))
                    n=item['cqt'].shape[1];start=max(0,min(n-192,center-96));end=min(n,start+192)
                    view=random.randrange(item['cqt'].shape[0]);result=model(item['cqt'][view,start:end].cuda())
                    targets=item['targets'][start:end].cuda();loss=supervised(result['logits'],targets)
                    known=item['known'][start:end].cuda()
                    if known.any():loss+=.1*F.binary_cross_entropy_with_logits(result['pitch'][known],item['pitch'][start:end].cuda()[known])
                    if method=='extension_presence':loss+=.3*presence_loss(result['logits'],targets)
                    if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
                    losses.append(float(loss.detach()))
                score=validate()
                if score<best:best,epoch_best,state=score,epoch,copy.deepcopy(model.state_dict())
                history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_loss=score))
                print(seed,method,history[-1],flush=True)
            path=MODELS/f'{method}-{seed}.pt'
            torch.save(dict(state=state,encoder_sha256=native.sha256,training_protocol_sha256=sha(pp),method=method,seed=seed),path)
            run=dict(method=method,seed=seed,checkpoint=path.name,sha256=sha(path),best_epoch=epoch_best,
                steps=480,history=history,elapsed_seconds=time.monotonic()-started)
            save(path.with_suffix('.json'),run);reports.append(run)
            del model,optimizer,state;torch.cuda.empty_cache()
    save(MODELS/'complete.json',dict(runs=reports,training_protocol_sha256=sha(pp),total_optimizer_steps=4320,
        test_caches_loaded_for_selection=False,production_model_changed=False))


if __name__=='__main__':main()
