"""Frozen-protocol preparation, GPU training, and sealed diagnostics."""
import argparse
from collections import defaultdict,Counter
import copy
import json
import random
import time
import numpy as np
import torch
from .dual_axis import OUT,DATA,METHODS,SEEDS,ExtensionEvidence,supervised,invariant_loss,sensitivity_loss
from .native import ROOT,Native,SR,HOP,SIZES
from .next_data import save,sha

PAIRS=[('maj','maj7',11),('min','min7',10),('7','9',14),('maj7','maj9',14),('min7','min9',14)]


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def prepare():
    from . import complex_data as synth
    from .complex_catalog import FAMILIES,PITCHES,candidates,shared_targets
    from evaluation.robustness.mix_diagnostic import distortion,room
    import librosa
    DATA.mkdir(parents=True,exist_ok=True)
    protocol=dict(pairs=PAIRS,instances_per_pair=72,split='indices0..47train48..59val60..71test',
        seed=2026120100,source_soundfont_sha256=sha(synth.FONT),
        voices=['A_clean','A_changed','B_clean','B_changed'],programs=synth.PROGRAMS,
        source_real_manifest_sha256=sha(ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'),
        production_changed=False)
    if (OUT/'data-protocol.json').exists():
        assert read(OUT/'data-protocol.json')==protocol
    save(OUT/'data-protocol.json',protocol);synth.initialize();rows=[]
    for family,(qa,qb,interval) in enumerate(PAIRS):
        for i in range(72):
            identity=f'p{family}-{i:03}';path=DATA/(identity+'.npz')
            split='train' if i<48 else 'val' if i<60 else 'test'
            rng=np.random.default_rng(2026120100+family*1000+i);root=i%12
            pitches=[36+root]+[48+root+p+12*int(rng.integers(0,2)) for p in FAMILIES[qa]]
            notes=[dict(pitch=int(p),start=.25+float(rng.uniform(0,.09)),end=2.85-float(rng.uniform(0,.08)),velocity=int(rng.integers(65,111))) for p in sorted(set(pitches))]
            added=copy.deepcopy(notes[int(rng.integers(0,len(notes)))]);added['pitch']=48+root+interval+12*int(rng.integers(0,2));added['velocity']=int(rng.integers(65,111))
            n2=notes+[added];program=synth.PROGRAMS[split][i%len(synth.PROGRAMS[split])]
            event=dict(start=max(n['start'] for n in n2)+.15,end=min(n['end'] for n in n2)-.15)
            options=[candidates([n['pitch'] for n in v]) for v in [notes,n2]]
            intended=[PITCHES[root]+':'+q+'/1' for q in (qa,qb)]
            for labels,label in zip(options,intended):assert label in labels
            metadata=dict(id=identity,split=split,family=qa+'->'+qb,program=program,cache=path.name,
                start=event['start'],end=event['end'],notes=[notes,n2],candidates=options,intended=intended,duration=3.2)
            if not path.exists():
                waves=[]
                for v in (notes,n2):
                    clean=synth.render([dict(notes=v)],program,3.2)
                    changed=distortion(clean,3.+i%5) if i%2 else room(clean,SR,2026120100+family*1000+i)
                    waves.extend([clean,changed])
                features=[]
                for wave in waves:
                    wave=wave*min(1.,.95/max(float(np.max(np.abs(wave))),1e-8))
                    cqt=np.abs(librosa.hybrid_cqt(wave,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('F#0'),bins_per_octave=36,n_bins=288,tuning=None)).astype(np.float32)
                    features.append(librosa.amplitude_to_db(cqt,ref=np.max).T[:,18:270])
                n=len(features[0]);use=(np.arange(n)*HOP/SR>=event['start'])&(np.arange(n)*HOP/SR<event['end'])
                targets=np.full((4,n,6),-100,np.int64)
                for v in range(4):targets[v,use]=shared_targets(options[v//2],synth.CHORD)
                np.savez_compressed(path,cqt=np.asarray(features,dtype=np.float16),targets=targets)
            metadata['cache_sha256']=sha(path);rows.append(metadata)
        print('Prepared pair family',qa,qb,flush=True)
    save(DATA/'manifest.json',rows)
    native=Native(0)
    for i,row in enumerate(rows):
        if row['split']=='test':continue
        feature_cache(native,row,True)
        if (i+1)%24==0:print('Cached paired backbone',i+1,flush=True)
    real=real_rows()
    for i,row in enumerate(real):
        if row['split']=='test':continue
        feature_cache(native,row,False)
        if (i+1)%24==0:print('Cached real backbone',i+1,flush=True)
    save(OUT/'preparation.json',dict(paired_records=len(rows),paired_views=len(rows)*4,split_counts={s:sum(r['split']==s for r in rows) for s in ['train','val','test']},
        backbone_sha256=native.sha256,manifest_sha256=sha(DATA/'manifest.json'),real_training_records=sum(r['split']=='train' for r in real),
        raw_concert_accuracy_not_established=True))


def real_rows():
    rows=[json.loads(s) for s in (ROOT/'runs/robustness/large-cache-v1/manifest.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    return [r for r in rows if r['condition'] in (['clean','overdrive','unseen_hardclip'] if r['split']=='test' else ['clean','overdrive'])]


def feature_cache(native,row,synthetic):
    target=DATA/('features-'+row['id']+'.npz' if synthetic else 'real-'+row['identity']+'.npz')
    if target.exists():return target
    source=DATA/row['cache'] if synthetic else ROOT/'runs/robustness/large-cache-v1'/row['cache']
    if synthetic:assert sha(source)==row['cache_sha256']
    with np.load(source) as z:x=z['cqt'].astype(np.float32);targets=z['targets'].copy()
    if x.ndim==2:x=x[None];targets=targets[None]
    hs=[];bases=[]
    for view in x:
        h=native.hidden(view)
        with torch.no_grad():base=native.head(torch.tensor(h,device='cuda')).cpu().numpy()
        hs.append(h);bases.append(base)
    np.savez_compressed(target,cqt=x.astype(np.float16),hidden=np.asarray(hs,dtype=np.float16),base=np.asarray(bases,dtype=np.float32),targets=targets)
    return target


def tensors(path,start=None,end=None):
    with np.load(path) as z:
        return {k:torch.tensor(z[k][:,start:end].astype(np.int64 if k=='targets' else np.float32),device='cuda') for k in z.files}


def train():
    native=Native(0);models=OUT/'models';models.mkdir(exist_ok=True)
    if (models/'complete.json').exists():raise ValueError('Already trained; do not overwrite selected runs')
    protocol=dict(methods=METHODS,seeds=SEEDS,epochs=6,steps_per_epoch=120,learning_rate=.001,
        source_cycle=['paired','paired','paired','real'],backbone_sha256=native.sha256,
        manifest_sha256=sha(DATA/'manifest.json'),validation='half paired CE half real CE, epoch0 eligible',
        invariant_weight=.3,sensitivity_weight=.3,sensitivity_margin=.7,production_changed=False,
        test_used_for_selection=False,trained_heads='four extension residuals; root/triad and bass frozen')
    save(OUT/'training-protocol.json',protocol)
    synthetic=read(DATA/'manifest.json');real=real_rows()
    pools={s:{'paired':[feature_cache(native,r,True) for r in synthetic if r['split']==s],
              'real':[feature_cache(native,r,False) for r in real if r['split']==s]} for s in ['train','val']}
    # Cache only the small fixed validation tensors on GPU, never test tensors.
    validation={k:[] for k in ['paired','real']}
    for source,paths in pools['val'].items():
        for path in paths:
            with np.load(path) as z:n=z['cqt'].shape[1]
            start=max(0,n//2-96);validation[source].append(tensors(path,start,min(n,start+192)))
    runs=[]
    for seed in SEEDS:
        for method in METHODS:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=ExtensionEvidence().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            def validate():
                model.eval();scores=[]
                with torch.no_grad():
                    for items in validation.values():scores.append(np.mean([float(supervised(model(d['cqt'],d['hidden'],d['base']),d['targets'])) for d in items]))
                return float(np.mean(scores))
            best=validate();state=copy.deepcopy(model.state_dict());best_epoch=0;history=[dict(epoch=0,validation_loss=best)];started=time.monotonic()
            for epoch in range(1,7):
                model.train();losses=[]
                for step in range(120):
                    source='real' if step%4==3 else 'paired';path=random.choice(pools['train'][source])
                    with np.load(path) as z:n=z['cqt'].shape[1]
                    start=random.randrange(max(1,n-192+1));d=tensors(path,start,min(n,start+192))
                    logits=model(d['cqt'],d['hidden'],d['base']);loss=supervised(logits,d['targets'])
                    if source=='paired' and method!='supervised':loss=loss+.3*invariant_loss(logits,d['targets'])
                    if source=='paired' and method=='dual_axis':loss=loss+.3*sensitivity_loss(logits,d['targets'])
                    if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
                score=validate()
                if score<best:best,best_epoch,state=score,epoch,copy.deepcopy(model.state_dict())
                history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_loss=score));print(seed,method,history[-1],flush=True)
            path=models/f'{method}-{seed}.pt';torch.save(dict(state=state,protocol_sha256=sha(OUT/'training-protocol.json'),backbone_sha256=native.sha256),path)
            runs.append(dict(seed=seed,method=method,checkpoint=path.name,sha256=sha(path),best_epoch=best_epoch,history=history,elapsed_seconds=time.monotonic()-started))
            save(models/'progress.json',dict(runs=runs));del model,optimizer,state;torch.cuda.empty_cache()
    save(models/'complete.json',dict(runs=runs,total_optimizer_steps=6480,protocol_sha256=sha(OUT/'training-protocol.json'),test_used_for_selection=False,production_changed=False))


def evaluate():
    from evaluation.robustness.next_run import decoder,score_record
    from evaluation.robustness.complex_run import structures,measure,rates
    from evaluation.robustness.metrics import frame_reference
    models_dir=OUT/'models';complete=read(models_dir/'complete.json');native=Native(0);dec=decoder();get=structures(native)
    assert sha(OUT/'training-protocol.json')==complete['protocol_sha256']
    models={'C0':None}
    for run in complete['runs']:
        path=models_dir/run['checkpoint'];assert sha(path)==run['sha256']
        state=torch.load(path,map_location='cuda',weights_only=True);assert state['backbone_sha256']==native.sha256
        model=ExtensionEvidence().cuda().eval();model.load_state_dict(state['state']);models[run['method']+'_'+str(run['seed'])]=model
    totals=defaultdict(Counter);records=[];pair_diagnostics=defaultdict(Counter)
    jobs=[(True,r) for r in read(DATA/'manifest.json') if r['split']=='test']+[(False,r) for r in real_rows() if r['split']=='test']
    for index,(synthetic,row) in enumerate(jobs):
        data=tensors(feature_cache(native,row,synthetic));n=data['cqt'].shape[1];times=np.arange(n)*HOP/SR
        weights=np.maximum(0,np.minimum(HOP/SR,row['duration']-times))
        for name,model in models.items():
            with torch.no_grad():logits=data['base'] if model is None else model(data['cqt'],data['hidden'],data['base'])
            if synthetic:
                y=data['targets'];diagnostic=pair_diagnostics[name]
                for k,part in enumerate(logits.split(SIZES,-1)):
                    if k<2:continue
                    predicted=part.argmax(-1)
                    for a,b in [(0,2),(1,3)]:
                        use=(y[a,:,k]==0)&(y[b,:,k]>0)
                        diagnostic['changed_component_frames']+=int(use.sum())
                        diagnostic['both_correct_frames']+=int(((predicted[a]==y[a,:,k])&(predicted[b]==y[b,:,k])&use).sum())
                    for a,b in [(0,1),(2,3)]:
                        use=(y[a,:,k]>=0)&(y[a,:,k]==y[b,:,k])
                        diagnostic['same_component_frames']+=int(use.sum())
                        diagnostic['same_prediction_frames']+=int(((predicted[a]==predicted[b])&use).sum())
            for view,v in enumerate(logits):
                if synthetic:
                    options=row['candidates'][view//2];intended=row['intended'][view//2]
                    refs=[[intended]+[s for s in options if s!=intended] if row['start']<=t<row['end'] else [] for t in times]
                    condition='paired_clean' if view%2==0 else 'paired_changed'
                else:
                    labels,_=frame_reference(row['reference'],n,row['duration']);refs=[[l] if l!='X' else [] for l in labels];condition=row['condition']
                probabilities=[p.softmax(-1).cpu().numpy() for p in v.split(SIZES,-1)]
                prediction=dec.decode([np.maximum(p,1e-8) for p in probabilities],np.ones(n,dtype=int))
                c=measure(refs,prediction,weights,get);totals[condition+' / '+name].update(c)
                if not synthetic:
                    scored=score_record(native,row,prediction)
                    records.append(dict(condition=condition,model=name,recording_id=row['recording_id'],scores=scored['scores']))
        if (index+1)%12==0 or index+1==len(jobs):
            print('Evaluated sealed cases',index+1,'/',len(jobs),flush=True)
            save(OUT/'evaluation-progress.json',dict(completed=index+1,total=len(jobs)))
    strict={}
    for condition in ['clean','overdrive','unseen_hardclip']:
        for model in models:
            items=[r for r in records if r['condition']==condition and r['model']==model];metrics={}
            for metric in ['root','majmin','sevenths','full_structure']:
                seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items);correct=sum(r['scores'][metric]['correct_seconds'] for r in items)
                metrics[metric]=dict(accuracy=correct/seconds if seconds else None,seconds=seconds)
            strict[condition+' / '+model]=metrics
    save(OUT/'test-results.json',dict(summary={k:rates(v) for k,v in totals.items()},strict_real=strict,records=records,
        pair_diagnostics={k:dict(v)|dict(both_correct_rate=v['both_correct_frames']/v['changed_component_frames'],
            timbre_agreement_rate=v['same_prediction_frames']/v['same_component_frames']) for k,v in pair_diagnostics.items()},
        checkpoint_manifest_sha256=sha(models_dir/'complete.json'),production_changed=False,
        limitations=['singlefold controlled comparison, not production fivefold','real test is reused development material, not a new blind test',
            'synthetic paired controls use one SoundFont, not verified live recordings','no SheetSage2 modification or evaluation',
            'all seeds reported, no test-based selection']))
    print('All sealed evaluations complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','evaluate']);a=p.parse_args()
    globals()[a.stage]()
