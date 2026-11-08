"""Controlled validation-only optimization; does not change the deployed model."""
import argparse
from collections import Counter,defaultdict
import hashlib,json,math,os,random,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from .data import UnifiedFrames
from .adapters import digest,write
from .vocabulary import IGNORE,QUALITIES,VERSION
from .models import make_model,RootRelativeMLP,transpose_features
from .train import atomic_save


def sample_weights(dataset):
    counts=np.bincount(dataset.source.numpy(),minlength=len(dataset.records))
    groups=[r['dataset']+'|'+r['style'] for r in dataset.records]
    records_per_group=Counter(g for g,c in zip(groups,counts) if c)
    per_record=np.array([1/(c*records_per_group[g]) if c else 0 for g,c in zip(groups,counts)])
    return torch.from_numpy(per_record[dataset.source.numpy()]).double()


def class_weights(targets,size,mode):
    if mode=='none':return None
    values=targets[targets!=IGNORE];counts=torch.bincount(values,minlength=size).float()
    weights=torch.zeros(size);present=counts>0
    weights[present]=counts[present].rsqrt();weights[present]/=weights[present].mean()
    return weights.clamp(max=3)


def summarize(y,q,rp,qp,rl,ql):
    rm=y!=IGNORE;qm=q!=IGNORE;jm=rm&qm&(y<12)
    def fraction(correct,mask):return float(correct[mask].mean()) if mask.any() else None
    return dict(root_frames=int(rm.sum()),family_frames=int(qm.sum()),joint_frames=int(jm.sum()),
                root_accuracy=fraction(rp==y,rm),family_accuracy=fraction(qp==q,qm),joint_accuracy=fraction((rp==y)&(qp==q),jm),
                root_loss=float(rl[rm].mean()) if rm.any() else None,family_loss=float(ql[qm].mean()) if qm.any() else None,
                no_chord_frames=int((y==12).sum()),no_chord_accuracy=fraction(rp==y,y==12))


def collect_metrics(dataset,arrays):
    y,q,rp,qp,rl,ql,source=[np.concatenate(x) for x in zip(*arrays)]
    result=summarize(y,q,rp,qp,rl,ql)
    result['loss']=(result['root_loss'] or 0)+(result['family_loss'] or 0)
    per_record=[];by_group={}
    for sid in np.unique(source):
        mask=source==sid;record=dataset.records[int(sid)]
        per_record.append(dict(dataset=record['dataset'],style=record['style'],recording_id=record['recording_id'],**summarize(y[mask],q[mask],rp[mask],qp[mask],rl[mask],ql[mask])))
    for key in sorted({r['dataset']+'|'+r['style'] for r in per_record}):
        rows=[r for r in per_record if r['dataset']+'|'+r['style']==key]
        def mean(field):
            vals=[r[field] for r in rows if r[field] is not None]
            return sum(vals)/len(vals) if vals else None
        by_group[key]=dict(recordings=len(rows),record_macro_joint=mean('joint_accuracy'),record_macro_family=mean('family_accuracy'),record_macro_root=mean('root_accuracy'),root_loss=mean('root_loss'),family_loss=mean('family_loss'))
    # Target styles receive equal weight; sources within each style also receive equal weight.
    styles={}
    for style in ('rock','jazz'):
        gs=[g for k,g in by_group.items() if k.endswith('|'+style)]
        vals=[g['record_macro_joint'] for g in gs if g['record_macro_joint'] is not None]
        if vals:styles[style]=sum(vals)/len(vals)
    result['target_style_macro_joint']=sum(styles.values())/len(styles) if styles else None
    result['style_macro_joint']=styles
    losses=[g['root_loss']+g['family_loss'] for g in by_group.values() if g['root_loss'] is not None and g['family_loss'] is not None]
    result['source_macro_loss']=sum(losses)/len(losses) if losses else result['loss']
    for key,group in by_group.items():
        ids=[i for i,r in enumerate(dataset.records) if r['dataset']+'|'+r['style']==key]
        mask=np.isin(source,ids)
        group['frame_metrics']=summarize(y[mask],q[mask],rp[mask],qp[mask],rl[mask],ql[mask])
    result['by_source_style']=by_group;result['per_record']=per_record
    for name,true,pred,size in [('root',y,rp,13),('family',q,qp,len(QUALITIES))]:
        mask=true!=IGNORE;matrix=np.zeros((size,size),dtype=int);np.add.at(matrix,(true[mask],pred[mask]),1)
        result[name+'_confusion']=matrix.tolist()
        class_names=([str(i) for i in range(12)]+['N']) if name=='root' else QUALITIES
        result[name+'_classes']=[dict(label=label,support=int(matrix[i].sum()),predicted=int(matrix[:,i].sum()),
                                     recall=float(matrix[i,i]/matrix[i].sum()) if matrix[i].sum() else None,
                                     precision=float(matrix[i,i]/matrix[:,i].sum()) if matrix[:,i].sum() else None)
                                for i,label in enumerate(class_names)]
    return result


def epoch(model,loader,device,optimizer=None,augment=False,weights=(None,None),smoothing=0):
    model.train(optimizer is not None);arrays=[];oracle_correct=oracle_count=0
    for x,y,q,source in loader:
        x,y,q=x.to(device),y.to(device),q.to(device)
        if optimizer and augment:x,y=transpose_features(x,y,torch.randint(12,(len(x),),device=device))
        with torch.set_grad_enabled(optimizer is not None):
            roots,families=model(x,root_targets=y) if optimizer and isinstance(model,RootRelativeMLP) else model(x)
            raw_r=nn.functional.cross_entropy(roots,y,ignore_index=IGNORE,reduction='none')
            raw_q=nn.functional.cross_entropy(families,q,ignore_index=IGNORE,reduction='none')
            if optimizer:
                lr=nn.functional.cross_entropy(roots,y,weight=weights[0],ignore_index=IGNORE,reduction='none',label_smoothing=smoothing)
                lq=nn.functional.cross_entropy(families,q,weight=weights[1],ignore_index=IGNORE,reduction='none',label_smoothing=smoothing)
                loss=lr.sum()/(y!=IGNORE).sum().clamp_min(1)+lq.sum()/(q!=IGNORE).sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if optimizer is None and isinstance(model,RootRelativeMLP):
            with torch.no_grad():_,oracle=model(x,root_targets=y)
            oracle_correct+=int(((oracle.argmax(1)==q)&(q!=IGNORE)).sum().item());oracle_count+=int((q!=IGNORE).sum().item())
        arrays.append(tuple(t.detach().cpu().numpy() for t in [y,q,roots.argmax(1),families.argmax(1),raw_r,raw_q,source]))
    result=collect_metrics(loader.dataset,arrays)
    result['oracle_family_accuracy']=oracle_correct/oracle_count if oracle_count else None
    return result


def dataset(args,split,context=None):
    metadata=json.loads((args.data/'metadata.json').read_text())
    return UnifiedFrames(args.data/(split+'.jsonl'),Path(args.data_root or metadata['data_root']),args.cache,args.ffmpeg,
                         args.context if context is None else context,args.max_recordings_per_dataset,args.max_chunks_per_record)


def evaluate_run(args):
    state=torch.load(args.reference_run/'best.pt',map_location='cpu',weights_only=True)
    cfg=state['config']
    if digest(args.data/'val.jsonl')!=cfg['val_sha256']:raise ValueError('Reference validation manifest differs')
    val=dataset(args,'val',cfg['context']);device=torch.device(args.device)
    model=make_model(cfg).to(device);model.load_state_dict(state['model']);result=epoch(model,DataLoader(val,batch_size=args.batch_size),device)
    write(args.output,dict(reference_run=str(args.reference_run),checkpoint_sha256=digest(args.reference_run/'best.pt'),validation_manifest_sha256=digest(args.data/'val.jsonl'),epoch=state['epoch'],validation=result,test_evaluated=False))
    return result


def train(args):
    if args.epochs<1 or args.patience<4 or args.batch_size<1 or args.lr<=0 or not math.isfinite(args.lr):raise ValueError('Invalid optimization settings')
    if not 0<=args.label_smoothing<1:raise ValueError('Invalid label smoothing')
    torch.set_num_threads(2);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True);device=torch.device(args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'last.pt').exists() and not getattr(args,'resume',False):raise ValueError('Use a new experiment directory')
    write(args.output/'status.json',dict(state='running',stage='preparing_features'))
    trainset=dataset(args,'train');val=dataset(args,'val')
    if {r['group_id'] for r in trainset.used_records}&{r['group_id'] for r in val.used_records}:raise ValueError('Group leakage')
    config=dict(architecture=args.architecture,hidden=96 if args.architecture=='context-mlp-v1' else 192,dropout=.1 if args.architecture=='context-mlp-v1' else .15,
                context=args.context,feature_version='fft-chroma-bass-v1',vocabulary_version=VERSION,qualities=QUALITIES,
                train_sha256=trainset.fingerprint,val_sha256=val.fingerprint,seed=args.seed,device=str(device),
                sampling=args.sampling,augment_transpose=args.augment_transpose,class_balance=args.class_balance,label_smoothing=args.label_smoothing,
                learning_rate=args.lr,batch_size=args.batch_size,weight_decay=.001,scheduler=dict(factor=.5,patience=2,min_lr=1e-5),early_stopping_patience=args.patience,max_recordings_per_dataset=args.max_recordings_per_dataset,max_chunks_per_record=args.max_chunks_per_record,
                implementation_sha256=hashlib.sha256(b''.join((Path(__file__).parent/n).read_bytes() for n in ['optimize.py','models.py','data.py','vocabulary.py'])).hexdigest())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    generator=torch.Generator().manual_seed(args.seed)
    sampler=WeightedRandomSampler(sample_weights(trainset),len(trainset),replacement=True,generator=generator) if args.sampling=='group-record' else None
    loader=DataLoader(trainset,batch_size=args.batch_size,shuffle=sampler is None,sampler=sampler,generator=generator)
    valloader=DataLoader(val,batch_size=args.batch_size)
    model=make_model(config,trainset.x.shape[1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=2,min_lr=1e-5)
    w=[class_weights(t,size,args.class_balance) for t,size in [(trainset.y,13),(trainset.q,len(QUALITIES))]]
    if args.augment_transpose:w[0]=None  # Pitch augmentation already balances pitched roots.
    w=tuple(t.to(device) if t is not None else None for t in w)
    write(args.output/'run.json',dict(config,signature=signature,selection_metric='target_style_macro_joint',test_evaluated=False,
                                   train_records=trainset.used_records,val_records=val.used_records,warning='A validation-tuned experiment, not an independent test result.'))
    history=[];best_score=-1.;best_loss=float('inf');bad=0;start=0
    if getattr(args,'resume',False):
        state=torch.load(args.output/'last.pt',map_location=device,weights_only=True)
        if state['signature']!=signature:raise ValueError('Resume fingerprint mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        history=state['history'];start=state['epoch'];best_score=state['best_selection_score'];best_loss=state['best'];bad=state['bad']
        torch.set_rng_state(state['rng'].cpu());generator.set_state(state['loader_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    started=time.monotonic()
    for i in range(start,args.epochs):
        training=epoch(model,loader,device,optimizer,args.augment_transpose,w,args.label_smoothing)
        training['family_conditioning']='reference_root' if isinstance(model,RootRelativeMLP) else 'unconditional'
        validation=epoch(model,valloader,device)
        validation['family_conditioning']='predicted_root' if isinstance(model,RootRelativeMLP) else 'unconditional'
        score=validation['target_style_macro_joint']
        if score is None:score=validation['joint_accuracy']
        if score is None:raise ValueError('No joint supervision in validation')
        scheduler.step(validation['source_macro_loss'])
        improved=score>best_score+1e-4
        if improved:best_score=score;best_loss=validation['loss'];bad=0
        else:bad+=1
        record=dict(epoch=i+1,learning_rate=optimizer.param_groups[0]['lr'],train=training,validation=validation)
        history.append(record)
        state=dict(config=config,signature=signature,epoch=i+1,best=best_loss,best_selection_score=best_score,bad=bad,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),history=history,
                   rng=torch.get_rng_state(),loader_rng=generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        atomic_save(args.output/'last.pt',state)
        if improved:atomic_save(args.output/'best.pt',state)
        write(args.output/'history.json',history)
        print(json.dumps(dict(epoch=i+1,lr=record['learning_rate'],train_loss=training['loss'],val_loss=validation['loss'],macro_joint=score,root_accuracy=validation['root_accuracy'],family_accuracy=validation['family_accuracy'],bad_epochs=bad)),flush=True)
        if bad>=args.patience:break
    report=dict(signature=signature,epochs_completed=len(history),best_validation_loss=best_loss,best_selection_score=best_score,selection_metric='target_style_macro_joint',
                elapsed_seconds=time.monotonic()-started,test_evaluated=False,train_frames=len(trainset),val_frames=len(val),device=str(device))
    write(args.output/'summary.json',report);write(args.output/'status.json',dict(state='completed',summary=report));return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--data-root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--ffmpeg',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--reference-run',type=Path);p.add_argument('--architecture',choices=['context-mlp-v1','root-relative-mlp-v2'],default='root-relative-mlp-v2')
    p.add_argument('--sampling',choices=['natural','group-record'],default='group-record');p.add_argument('--class-balance',choices=['none','sqrt'],default='none');p.add_argument('--augment-transpose',action='store_true')
    p.add_argument('--label-smoothing',type=float,default=0);p.add_argument('--epochs',type=int,default=40);p.add_argument('--patience',type=int,default=12);p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--context',type=int,default=5);p.add_argument('--seed',type=int,default=1738)
    p.add_argument('--max-recordings-per-dataset',type=int,default=0);p.add_argument('--max-chunks-per-record',type=int,default=0);a=p.parse_args()
    if a.reference_run:print(json.dumps(evaluate_run(a)))
    else:
        if (a.output/'last.pt').exists() and not a.resume:p.error('Existing experiment; choose a new output or use --resume')
        try:print(json.dumps(train(a)))
        except BaseException as exc:
            a.output.mkdir(parents=True,exist_ok=True);write(a.output/'status.json',dict(state='failed',error=type(exc).__name__));raise

if __name__=='__main__':main()
