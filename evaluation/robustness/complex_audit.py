"""Measure extension omission in the production-style fivefold ensemble."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import numpy as np
import torch
from training.robustness.native import ROOT,Native,SIZES
from training.robustness.next_data import save,sha
from .paired_run import model_probabilities
from .next_run import decoder,score_record
from .metrics import frame_reference

OUT=ROOT/'runs/robustness/complex-audit-v1'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    natives=[Native(i) for i in range(5)];native=natives[0];dec=decoder()
    manifest=ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'
    rows=[json.loads(s) for s in manifest.read_text().splitlines()]
    rows=[r for r in rows if r['split']=='test' and r['condition']=='clean']
    @lru_cache(maxsize=4096)
    def structure(label):
        if label=='X':return None
        try:
            a=tuple(int(v) for v in native.chord(label).to_numpy())
            if label=='N':return a
            encoded=(a[0],a[1]+1,*a[2:])
            return a if all(0<=v<n for v,n in zip(encoded,SIZES)) else None
        except Exception:return None
    metrics=defaultdict(Counter);families=defaultdict(Counter);confusions=defaultdict(Counter);records=[]
    available={tuple(a) for a,name in dec.known_chord_array}
    coverage=Counter();head_misses=Counter()
    for index,row in enumerate(rows):
        with np.load(manifest.parent/row['cache']) as z:x=torch.from_numpy(z['cqt'].copy())
        probs=[model_probabilities(n,None,x)[0] for n in natives]
        average=[np.mean([p[i] for p in probs],0) for i in range(6)]
        safe=[np.maximum(p,1e-8) for p in average];names,obs=dec.get_chord_tag_obs(safe)
        variants={'acoustic_frame':[names[i] for i in obs.argmax(1)],
            'hmm':dec.decode(safe,np.ones(len(x),dtype=int))}
        reference,weights=frame_reference(row['reference'],len(x),row['duration'])
        for r,w in zip(reference,weights):
            if r=='X' or w<=0:continue
            coverage['known_reference_seconds']+=w;a=structure(r)
            if a is None:coverage['unrepresentable_reference_seconds']+=w;continue
            coverage['representable_seconds']+=w
            if any(v>0 for v in a[2:]) and a[0]>0:
                coverage['complex_seconds']+=w
                if a not in available:coverage['complex_not_in_decoder_vocabulary_seconds']+=w
        for t,(r,w) in enumerate(zip(reference,weights)):
            a=structure(r)
            if a is None or a[0]<=0 or not any(v>0 for v in a[2:]) or w<=0:continue
            for k,head in enumerate(['seventh','ninth','eleventh','thirteenth'],2):
                if a[k]>0:
                    head_misses[head+'_reference_seconds']+=w
                    prediction=int(average[k][t].argmax())
                    if prediction==0:head_misses[head+'_acoustic_absent_seconds']+=w
                    if prediction==a[k]:head_misses[head+'_acoustic_correct_seconds']+=w
        for method,labels in variants.items():
            for r,e,w in zip(reference,labels,weights):
                a,b=structure(r),structure(e)
                if a is None or a[0]<=0 or not any(v>0 for v in a[2:]) or w<=0:continue
                m=metrics[method];m['complex_seconds']+=w
                family=r.split(':',1)[1].split('/')[0];f=families[method+' / '+family];f['seconds']+=w
                if a==b:m['full_correct_seconds']+=w;f['full_correct_seconds']+=w
                if b is not None and b[0]==a[0]:
                    m['same_triad_seconds']+=w
                    if all(v==0 for v in b[2:]):
                        m['same_triad_all_extensions_absent_seconds']+=w
                        f['same_triad_all_extensions_absent_seconds']+=w
                    if any(a[k]>0 and b[k]==0 for k in range(2,6)):
                        m['same_triad_some_extension_absent_seconds']+=w
                        confusions[method+' / '+r][e]+=w
            if method=='hmm':records.append(score_record(native,row,labels))
        if (index+1)%16==0 or index+1==len(rows):print('Complex audited',index+1,'/',len(rows),flush=True)
    overall={}
    for metric in ['root','tetrads','full_structure']:
        seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in records)
        correct=sum(r['scores'][metric]['correct_seconds'] for r in records)
        overall[metric]=dict(accuracy=correct/seconds,evaluated_seconds=seconds)
    summary={}
    for method,m in metrics.items():
        summary[method]=dict(m)
        summary[method].update(full_accuracy=m['full_correct_seconds']/m['complex_seconds'],
            same_triad_all_extensions_absent_rate=m['same_triad_all_extensions_absent_seconds']/m['complex_seconds'],
            same_triad_some_extension_absent_rate=m['same_triad_some_extension_absent_seconds']/m['complex_seconds'])
    save(OUT/'report.json',dict(model='original ChordFormer fivefold ensemble with native HMM',
        input='112 clean held-out GuitarSet segments, reused development data',source_manifest_sha256=sha(manifest),
        weight_hashes={str(n.fold):n.sha256 for n in natives},overall=overall,summary=summary,
        reference_coverage=dict(coverage),extension_head_counts=dict(head_misses),
        families={k:dict(v) for k,v in families.items()},
        most_common_omissions=sorted([dict(reference=k,prediction=e,seconds=w) for k,items in confusions.items()
            for e,w in items.items()],key=lambda r:r['seconds'],reverse=True)[:40],
        limitations=['dataset references, not independently verified user audio','upstream pretraining overlap unknown',
            'complex subset requires representable seventh/ninth/eleventh/thirteenth/sixth component',
            'overall strict structure treats unrepresentable reference labels as incorrect; subset excludes them',
            'sampled clean guitar does not establish real concert accuracy'],production_model_changed=False))
    print(json.dumps(dict(overall=overall,summary=summary,coverage=dict(coverage)),indent=2),flush=True)


if __name__=='__main__':main()
