"""Frozen clean retention and historical weak-live checks for every paired seed."""
import argparse
from collections import defaultdict
import json
import numpy as np
import torch
from training.robustness.native import ROOT,Native,HOP,SR
from training.robustness.paired_data import OUT,MODELS
from training.robustness.paired_model import PairedChordModel
from training.robustness.next_data import save,sha
from .paired_run import model_probabilities
from .next_run import decoder,score_record
from .metrics import chord_scores
from .live_audit import labels_at,intervals
from .soft_boundary import decode as boundary_decode


def summarize(stage,records,files):
    grouped=defaultdict(list)
    for r in records:grouped[r['method']].append(r)
    summary={}
    for name,items in grouped.items():
        summary[name]={}
        for metric,value in items[0]['scores'].items():
            if 'correct_seconds' not in value:continue
            correct=sum(r['scores'][metric]['correct_seconds'] for r in items)
            seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
            summary[name][metric]=dict(accuracy=correct/seconds if seconds else None,correct_seconds=correct,evaluated_seconds=seconds)
    save(OUT/(stage+'-guard-v3.json'),dict(summary=summary,records=records,
        files=files,selected_weights_sha256=sha(MODELS/'complete.json'),production_model_changed=False,
        metric='historical weak-reference agreement, NOT concert accuracy' if stage=='live' else 'reused GuitarSet held-out split chord agreement',
        limitations=['historical development set, not blind','unknown upstream pretraining overlap','no musician-verified concert ground truth']))


def main(stage):
    native=Native(0);dec=decoder();models={'C0':None}
    complete=json.loads((MODELS/'complete.json').read_text())
    for run in complete['runs']:
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Checkpoint changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        if state['encoder_sha256']!=native.sha256:raise ValueError('Wrong backbone')
        model=PairedChordModel(native.net.chordfor).cuda().eval()
        model.load_state_dict(state['state']);models[run['method']+'_'+str(run['seed'])]=model
    if stage=='clean':
        source=ROOT/'runs/robustness/large-cache-v1'
        rows=[json.loads(s) for s in (source/'manifest.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['split']=='test' and r['condition']=='clean']
    else:
        source=ROOT/'runs/robustness/large-live-v1'
        rows=json.loads((source/'manifest.json').read_text())['cases']
    records=[]
    for index,row in enumerate(rows):
        if stage=='clean':
            with np.load(source/row['cache']) as z:x=torch.from_numpy(z['cqt'].copy())
        else:
            if sha(source/row['audio'])!=row['audio_sha256'] or sha(source/row['proxy'])!=row['proxy_sha256']:
                raise ValueError('Historical live inputs changed')
            features,duration=native.cqt(source/row['audio']);x=torch.from_numpy(features)
            proxy=json.loads((source/row['proxy']).read_text())
            times=np.arange(0,row['duration'],.1);reference=labels_at(proxy['scored_reference'],times).tolist()
        for method,model in models.items():
            prob,boundary=model_probabilities(native,model,x);safe=[np.maximum(p,1e-8) for p in prob]
            variants={method+'__native':dec.decode(safe,np.ones(len(x),dtype=int))}
            if model is not None:
                names,obs=dec.get_chord_tag_obs(safe)
                variants[method+'__soft_boundary']=boundary_decode(obs,names,boundary)
            for name,labels in variants.items():
                if stage=='clean':
                    result=score_record(native,row,labels);result.pop('boundaries')
                else:
                    chords=intervals(labels,HOP/SR,row['duration'])
                    estimated=labels_at(chords,times).tolist()
                    result=dict(song=row['id'],scores=chord_scores(reference,estimated,np.full(len(times),.1)))
                    save(OUT/'live-predictions-v3'/name/(row['id']+'.json'),dict(chords=chords,duration=row['duration']))
                result['method']=name;records.append(result)
        print(stage,index+1,'/',len(rows),flush=True)
        # Recoverable progress; no model selection is performed here.
        save(OUT/(stage+'-guard-v3-progress.json'),dict(records=records,completed=index+1,total=len(rows)))
    summarize(stage,records,len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['clean','live']);main(p.parse_args().stage)
