"""Historical weak-live guard for all seeds; explicitly not concert accuracy."""
from collections import defaultdict
import json
import numpy as np
import torch
from training.robustness.native import ROOT,HOP,SR
from training.robustness.complex_catalog import OUT
from training.robustness.next_data import save,sha
from .complex_run import load
from .paired_run import model_probabilities
from .live_audit import labels_at,intervals
from .metrics import chord_scores


def main():
    native,models,original,expanded=load();source=ROOT/'runs/robustness/large-live-v1'
    manifest=json.loads((source/'manifest.json').read_text());records=[]
    for row in manifest['cases']:
        if sha(source/row['audio'])!=row['audio_sha256'] or sha(source/row['proxy'])!=row['proxy_sha256']:
            raise ValueError('Frozen live source changed')
        features,duration=native.cqt(source/row['audio']);features=torch.from_numpy(features)
        proxy=json.loads((source/row['proxy']).read_text());times=np.arange(0,row['duration'],.1)
        reference=labels_at(proxy['scored_reference'],times).tolist()
        for method,model in models.items():
            prob,_=model_probabilities(native,model,features);safe=[np.maximum(p,1e-8) for p in prob]
            for name,dec in ([('original',original),('expanded',expanded)] if method=='C0' else [('expanded',expanded)]):
                labels=dec.decode(safe,np.ones(len(features),dtype=int));chords=intervals(labels,HOP/SR,row['duration'])
                estimated=labels_at(chords,times).tolist();key=method+' / '+name
                scores=chord_scores(reference,estimated,np.full(len(times),.1))
                records.append(dict(song=row['id'],method=key,scores=scores))
                save(OUT/'live-predictions'/key.replace(' / ','__')/(row['id']+'.json'),dict(chords=chords,duration=row['duration']))
        print('Live complex guard',row['id'],flush=True)
    grouped=defaultdict(list)
    for r in records:grouped[r['method']].append(r)
    summary={}
    for method,items in grouped.items():
        summary[method]={}
        for metric in ['root','majmin']:
            correct=sum(r['scores'][metric]['correct_seconds'] for r in items)
            seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
            summary[method][metric]=dict(agreement=correct/seconds,eligible_seconds=seconds)
    save(OUT/'live-guard.json',dict(summary=summary,records=records,
        metric='weak-reference agreement, NOT human-verified accuracy',input_seconds=720,
        performance_error_free_verified=False,used_for_training_or_checkpoint_selection=False,
        new_blind_real_concert_set=False,production_model_changed=False))


if __name__=='__main__':main()
