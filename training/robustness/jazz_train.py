"""Real-jazz NNLS feature diagnostic; explicitly NOT a ChordFormer checkpoint."""
import copy
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from .jazz_annotations import OUT
from .jazz_features import DATA
from .jazz_model import JazzRoot,JazzExtensions,masked_loss
from .next_data import save,sha

MODELS=OUT/'models'
METHODS=['closed_flat','partial_flat','partial_root']
SEEDS=[20261129,20261130,20261131]


def load_data(split):
    rows=[r for r in json.loads((DATA/'manifest.json').read_text(encoding='utf-8-sig')) if r['split']==split]
    parts={k:[] for k in ['x','root','quality','closed','partial','weights']}
    for row in rows:
        path=DATA/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Jazz feature cache changed')
        with np.load(path) as z:
            known=z['root']>=0
            for k in parts:parts[k].append(z[k][known].copy())
    return {k:torch.as_tensor(np.concatenate(v),device='cuda') for k,v in parts.items()}


def classify_loss(logits,target):
    known=target>=0
    return F.cross_entropy(logits[known],target[known]) if known.any() else logits.sum()*0


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for jazz feature experiment')
    torch.set_num_threads(4);MODELS.mkdir(exist_ok=True)
    if (MODELS/'complete.json').exists():raise ValueError('Feature experiment already complete')
    protocol=dict(seeds=SEEDS,methods=METHODS,manifest_sha256=sha(DATA/'manifest.json'),
        root_epochs=6,extension_epochs=6,steps_per_epoch=120,batch_size=512,learning_rate=1e-3,
        roots='estimated13-way root/N posterior, never gold root supplied to extension inference',
        root_auxiliary_quality_weight=.25,root_frozen_for_extensions=True,
        source='author-extracted real JAAH NNLS chroma49-d context features',
        selection='validation CE; roots rootCE+0.25qualityCE, extensions common partial-label CE; epoch0 eligible',
        extension_batch='256 uniform frames +128 explicit-positive focus component +128 annotated N frames',
        unverified_absence_inside_harmonic_music_not_used_as_negative=True,
        closed_control='baseline intentionally treats unspecified symbol components as zero; not adopted as acoustic truth',
        condition='probability-weighted circularly shifted12-bin profiles, column-origin offset learned; absolute hidden retained',
        test_features_loaded_for_selection=False,model_type='NNLS-feature diagnostic, NOT ChordFormer fine-tuning',
        production_model_changed=False)
    pp=OUT/'training-protocol.json'
    if pp.exists() and json.loads(pp.read_text(encoding='utf-8-sig'))!=protocol:raise ValueError('Feature-training protocol changed')
    save(pp,protocol);train=load_data('train');val=load_data('val');runs=[];roots=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);generator=torch.Generator(device='cuda').manual_seed(seed)
        root=JazzRoot().cuda();optimizer=torch.optim.AdamW(root.parameters(),lr=1e-3,weight_decay=.01)
        def root_validate():
            root.eval();sums=[]
            with torch.no_grad():
                for start in range(0,len(val['x']),4096):
                    stop=start+4096;_,r,q=root(val['x'][start:stop])
                    sums.append((float(classify_loss(r,val['root'][start:stop])+.25*classify_loss(q,val['quality'][start:stop])),len(r)))
            return sum(v*n for v,n in sums)/sum(n for v,n in sums)
        best=root_validate();best_state=copy.deepcopy(root.state_dict());best_epoch=0;history=[dict(epoch=0,validation_loss=best)]
        for epoch in range(1,7):
            root.train();losses=[]
            for step in range(120):
                ids=torch.randint(len(train['x']),(512,),device='cuda',generator=generator)
                _,r,q=root(train['x'][ids]);loss=classify_loss(r,train['root'][ids])+.25*classify_loss(q,train['quality'][ids])
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(root.parameters(),2.);optimizer.step();losses.append(float(loss.detach()))
            score=root_validate()
            if score<best:best,best_epoch,best_state=score,epoch,copy.deepcopy(root.state_dict())
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_loss=score));print(seed,'root',history[-1],flush=True)
        root.load_state_dict(best_state);root.eval().requires_grad_(False)
        root_path=MODELS/f'root-{seed}.pt';torch.save(dict(state=root.state_dict(),seed=seed,protocol_sha256=sha(pp)),root_path)
        root_report=dict(seed=seed,checkpoint=root_path.name,sha256=sha(root_path),best_epoch=best_epoch,history=history)
        save(root_path.with_suffix('.json'),root_report);roots.append(root_report)
        with torch.no_grad():
            for data in [train,val]:
                hidden=[];prob=[]
                for start in range(0,len(data['x']),4096):
                    h,r,_=root(data['x'][start:start+4096]);hidden.append(h);prob.append(r)
                data['hidden']=torch.cat(hidden);data['root_logits']=torch.cat(prob)
        positive=[torch.where(train['partial'][:,k]>0)[0] for k in range(4)]
        negatives=torch.where(train['root']==0)[0]
        if not len(negatives):raise ValueError('No annotation-confirmed N examples')
        for method in METHODS:
            torch.manual_seed(seed+7);generator=torch.Generator(device='cuda').manual_seed(seed+11)
            model=JazzExtensions(method=='partial_root').cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
            def validate():
                model.eval();sums=[]
                with torch.no_grad():
                    for start in range(0,len(val['x']),4096):
                        stop=start+4096;logits=model(val['x'][start:stop],val['hidden'][start:stop],val['root_logits'][start:stop])
                        sums.append((float(masked_loss(logits,val['partial'][start:stop])),len(logits)))
                return sum(v*n for v,n in sums)/sum(n for v,n in sums)
            best=validate();best_state=copy.deepcopy(model.state_dict());best_epoch=0;history=[dict(epoch=0,validation_loss=best)];started=time.monotonic()
            for epoch in range(1,7):
                model.train();losses=[]
                for step in range(120):
                    uniform=torch.randint(len(train['x']),(256,),device='cuda',generator=generator);pool=positive[step%4]
                    pos=pool[torch.randint(len(pool),(128,),device='cuda',generator=generator)] if len(pool) else uniform[:128]
                    neg=negatives[torch.randint(len(negatives),(128,),device='cuda',generator=generator)];ids=torch.cat([uniform,pos,neg])
                    logits=model(train['x'][ids],train['hidden'][ids],train['root_logits'][ids])
                    target=train['closed' if method=='closed_flat' else 'partial'][ids];loss=masked_loss(logits,target)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite jazz feature loss')
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();losses.append(float(loss.detach()))
                score=validate()
                if score<best:best,best_epoch,best_state=score,epoch,copy.deepcopy(model.state_dict())
                history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_loss=score));print(seed,method,history[-1],flush=True)
            path=MODELS/f'{method}-{seed}.pt'
            torch.save(dict(state=best_state,method=method,seed=seed,root_checkpoint_sha256=sha(root_path),protocol_sha256=sha(pp)),path)
            run=dict(method=method,seed=seed,checkpoint=path.name,sha256=sha(path),best_epoch=best_epoch,steps=720,history=history,elapsed_seconds=time.monotonic()-started)
            save(path.with_suffix('.json'),run);runs.append(run)
    save(MODELS/'complete.json',dict(roots=roots,runs=runs,root_optimizer_steps=2160,extension_optimizer_steps=6480,
        protocol_sha256=sha(pp),test_features_loaded_for_selection=False,not_a_ChordFormer_checkpoint=True,
        production_model_changed=False))


if __name__=='__main__':main()
