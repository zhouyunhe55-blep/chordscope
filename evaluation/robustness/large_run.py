"""Evaluate every fixed seed only AFTER all validation-selected runs finish."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from training.robustness.native import Native,ROOT,SIZES,vendor_context
from training.robustness.tone import ToneModel,TONE_SCHEMA
from training.robustness.tone_train import load,forward
from .metrics import frame_reference,chord_scores,boundaries,aggregate


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def grouped_delta(records,method,condition,metric):
    """Paired bootstrap over compositions; seeds remain paired within group."""
    selected=[r for r in records if r['condition']==condition]
    baseline={r['recording_id']:r for r in selected if r['method']=='C0'}
    by_group=defaultdict(list)
    for r in selected:
        if r['method']==method:by_group[r['group_id']].append(r)
    values=[]
    for group,items in sorted(by_group.items()):
        correct=sum(r['scores'][metric]['correct_seconds']-
            baseline[r['recording_id']]['scores'][metric]['correct_seconds'] for r in items)
        seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
        values.append((correct,seconds))
    if not values:return None
    x=np.asarray(values);rng=np.random.default_rng(20261128)
    draws=x[rng.integers(0,len(x),size=(2000,len(x)))].sum(axis=1)
    delta=draws[:,0]/draws[:,1]
    return dict(delta=float(x[:,0].sum()/x[:,1].sum()),
        composition_bootstrap_ci95=[float(v) for v in np.quantile(delta,[.025,.975])],
        compositions=len(values),resamples=2000,
        limitation='five composition groups; conditional on this seed and protocol')


def main():
    torch.set_num_threads(4)
    manifest=ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'
    models_root=ROOT/'runs/robustness/large-models-v1'
    completion=json.loads((models_root/'training-complete.json').read_text())
    fingerprint=digest(manifest)
    if completion['cache_manifest_sha256']!=fingerprint:raise ValueError('Wrong held-out data')
    output=ROOT/'runs/robustness/large-evaluation-v1';output.mkdir(parents=True,exist_ok=True)
    rows,data=load(manifest,{'test'});native=Native(0)
    models={'C0':ToneModel(native.net.chordfor.conformer_layers[-1],native.head,'C0').cuda().eval()}
    for run in completion['runs']:
        path=models_root/run['checkpoint'].replace('\\','/')
        if digest(path)!=run['checkpoint_sha256']:raise ValueError('Checkpoint changed after selection')
        state=torch.load(path,map_location='cuda',weights_only=True)
        if state['manifest_sha256']!=fingerprint or state['encoder_sha256']!=native.sha256 or state['feature_schema']!=TONE_SCHEMA:
            raise ValueError('Checkpoint mismatch')
        model=ToneModel(native.net.chordfor.conformer_layers[-1],native.head,run['method']).cuda().eval()
        model.load_state_dict(state['state'],strict=True)
        models[run['method']+'_'+str(run['seed'])]=model
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        decoder=XHMMDecoder(template_file='data/full_chord_list.txt')
    @lru_cache(maxsize=4096)
    def structure(label):
        if label=='X':return None
        try:
            value=tuple(native.chord(label).to_numpy().astype(int))
            return None if label!='N' and -2 in value else value
        except Exception:return None
    grouped=defaultdict(list);details=[]
    for i,row in enumerate(rows):
        item=data[row['recording_id'],row['condition']]
        reference,durations=frame_reference(row['reference'],len(item['prefix']),row['duration'])
        ref_structure=[structure(r) for r in reference]
        for method,model in models.items():
            with torch.no_grad():
                logits=forward(model,item)
                probs=[p.softmax(-1).cpu().numpy() for p in logits.split(SIZES,-1)]
            labels=decoder.decode([np.maximum(p,1e-8) for p in probs],np.ones(len(probs[0]),dtype=int))
            scores=chord_scores(reference,labels,durations)
            known=np.array(reference)!='X'
            correct=np.array([r is not None and r==structure(e) for r,e in zip(ref_structure,labels)])
            total=float(durations[known].sum());matched=float(durations[known & correct].sum())
            scores['full_structure']=dict(accuracy=matched/total if total else None,
                evaluated_seconds=total,correct_seconds=matched)
            record=dict(method=method,recording_id=row['recording_id'],performance_id=row['performance_id'],
                group_id=row['group_id'],condition=row['condition'],scores=scores,
                unsupported_reference_seconds=float(durations[known & np.array([r is None for r in ref_structure])].sum()),
                boundaries={str(t):boundaries(reference,labels,row['reference'],t) for t in (.1,.3)})
            grouped[method+' / '+row['condition']].append(record);details.append(record)
        if (i+1)%20==0 or i+1==len(rows):
            print('EVALUATED',i+1,'/',len(rows),'test views',flush=True)
    summary={key:aggregate(value) for key,value in grouped.items()}
    deltas={method+' / '+condition:{metric:grouped_delta(details,method,condition,metric)
        for metric in ('root','full_structure')}
        for method in models if method!='C0'
        for condition in sorted({r['condition'] for r in rows})}
    result=dict(summary=summary,details=details,paired_delta_vs_C0=deltas,
        training_complete_sha256=digest(models_root/'training-complete.json'),
        cache_manifest_sha256=fingerprint,production_model_changed=False,
        test_groups=sorted({r['group_id'] for r in rows}),
        independent_test_performances=len({r['performance_id'] for r in rows}),
        independent_test_segments=len({r['recording_id'] for r in rows}),
        test_condition_views=len(rows),
        limitations=['acoustic guitar with paired real microphone and synthetic effects; not a real-live accuracy benchmark',
            'only five composition groups, shared performers, unknown upstream pretraining overlap',
            'semi-automatic performed labels with manual verification; known timing-issue recordings excluded',
            'all seeds reported, no test-score checkpoint selection or production promotion'])
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('COMPLETE',len(details),'scored model/view pairs',flush=True)


if __name__=='__main__':main()
