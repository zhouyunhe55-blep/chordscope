"""Diagnose acoustic vs boundary bottlenecks; reference labels never enter decode."""
from collections import defaultdict
from functools import lru_cache
import json
import numpy as np
import torch
from training.robustness.native import ROOT,Native,probabilities,HOP,SR,vendor_context
from training.robustness.next_data import save,sha
from .metrics import frame_reference,chord_scores,aggregate,boundaries

OUT=ROOT/'runs/robustness/breakthrough-v1'


def reference_boundary_decode(observation,names,edges,step):
    """Constrain predictions to reference TIMES only, never reference chord names."""
    if observation.ndim!=2 or observation.shape[1]!=len(names):raise ValueError('Invalid acoustic observations')
    if not len(edges) or edges[0]!=0 or any(b<=a for a,b in zip(edges[:-1],edges[1:])):
        raise ValueError('Reference boundaries must be strictly increasing from zero')
    times=np.arange(len(observation))*step
    result=np.full(len(times),'X',dtype=object)
    for left,right in zip(edges[:-1],edges[1:]):
        use=(times>=left)&(times<right)
        if use.any():result[use]=names[int(observation[use].sum(0).argmax())]
    return result.tolist()


def main():
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'
    rows=[json.loads(s) for s in manifest.read_text().splitlines()]
    rows=[r for r in rows if r['split']=='test']
    native=Native(0)
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        decoder=XHMMDecoder(template_file='data/full_chord_list.txt')
    @lru_cache(maxsize=4096)
    def structure(label):
        if label=='X':return None
        try:
            v=tuple(native.chord(label).to_numpy().astype(int))
            return None if label!='N' and -2 in v else v
        except Exception:return None
    grouped=defaultdict(list);details=[];paired={}
    for i,row in enumerate(rows):
        with np.load(manifest.parent/row['cache']) as z:
            # Original final layer, same native prefix as all preceding controlled tests.
            prefix=torch.from_numpy(z['prefix'].copy()).cuda()
            with torch.no_grad():
                last=native.net.chordfor.conformer_layers[-1](prefix[:,None],None)[:,0]
                prob=[p.cpu().numpy() for p in probabilities(native.head,last)]
        names,obs=decoder.get_chord_tag_obs([np.maximum(p,1e-8) for p in prob])
        times_only=sorted({0.,row['duration'],*[float(r['start']) for r in row['reference']],
                           *[float(r['end']) for r in row['reference']]})
        variants={'native_hmm':decoder.decode([np.maximum(p,1e-8) for p in prob],np.ones(len(obs),dtype=int)),
            'reference_boundaries':reference_boundary_decode(obs,names,times_only,HOP/SR)}
        ref,weights=frame_reference(row['reference'],len(obs),row['duration'])
        for method,labels in variants.items():
            scores=chord_scores(ref,labels,weights)
            valid=(np.array(ref)!='X')&(weights>0)
            full=np.array([structure(r) is not None and structure(r)==structure(e) for r,e in zip(ref,labels)])
            total=float(weights[valid].sum());correct=float(weights[valid&full].sum())
            scores['full_structure']=dict(accuracy=correct/total if total else None,
                correct_seconds=correct,evaluated_seconds=total)
            record=dict(method=method,recording_id=row['recording_id'],group_id=row['group_id'],
                condition=row['condition'],scores=scores,
                boundaries={str(t):boundaries(ref,labels,row['reference'],t) for t in (.1,.3)})
            details.append(record);grouped[method+' / '+row['condition']].append(record)
            # Preserve correctness masks, not candidate-dependent shifted reference timings.
            root=np.asarray(__import__('mir_eval').chord.root(ref,labels))==1
            paired[row['recording_id'],row['condition'],method]=(root,full,valid,weights)
        if (i+1)%40==0:print('Diagnosed',i+1,'/',len(rows),flush=True)
    transitions={}
    ids=sorted({r['recording_id'] for r in rows})
    for condition in ['overdrive','room_noise','microphone','unseen_hardclip']:
        transitions[condition]={}
        for metric,index in [('root',0),('full_structure',1)]:
            counts=dict(clean_correct_wet_wrong_seconds=0.,clean_wrong_wet_correct_seconds=0.,
                        both_wrong_seconds=0.,both_correct_seconds=0.,evaluated_seconds=0.)
            for name in ids:
                clean=paired[name,'clean','native_hmm'];wet=paired[name,condition,'native_hmm']
                if len(clean[index])!=len(wet[index]):raise ValueError('Paired frame grids differ')
                a,b=clean[index],wet[index];valid=clean[2]&wet[2];w=clean[3]
                for key,mask in [('clean_correct_wet_wrong_seconds',a&~b),
                    ('clean_wrong_wet_correct_seconds',~a&b),('both_wrong_seconds',~a&~b),
                    ('both_correct_seconds',a&b)]:counts[key]+=float(w[valid&mask].sum())
                counts['evaluated_seconds']+=float(w[valid].sum())
            transitions[condition][metric]=counts
    report=dict(summary={k:aggregate(v) for k,v in grouped.items()},details=details,
        paired_clean_wet=transitions,source_manifest_sha256=sha(manifest),
        interpretation='Reference-boundary acoustic classification diagnostic, NOT deployable inference or a guaranteed accuracy upper bound',
        limitations=['GuitarSet labels, not human-audited concert ground truth','reused development data',
            'oracle receives boundary TIMES only; labels used exclusively for scoring'])
    save(OUT/'guitarset-diagnostic.json',report)
    for key,value in report['summary'].items():print(key,round(value['root']['accuracy']*100,2),round(value['full_structure']['accuracy']*100,2),flush=True)


if __name__=='__main__':main()
