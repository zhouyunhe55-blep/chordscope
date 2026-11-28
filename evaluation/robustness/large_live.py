"""Cross-venue diagnostic: frozen chroma proxies, never claimed as true accuracy."""
import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from . import live_audit as audit
from .metrics import chord_scores
from training.robustness.native import Native,ROOT,SIZES,HOP,SR,vendor_context
from training.robustness.tone import ToneModel,tone_statistics,TONE_SCHEMA

OUTPUT=ROOT/'runs/robustness/large-live-v1'


def prepare():
    if (OUTPUT/'manifest.json').exists():raise ValueError('Cross-venue protocol already frozen')
    original=ROOT/'runs/robustness/live-audit'
    added=json.loads((audit.SOURCE/'additional-cases.json').read_text())
    base=copy.deepcopy(audit.CASES);extra=[]
    for item in added:
        match=next(c for c in base if c['title']==item['title'])
        match=copy.deepcopy(match)
        suffix={'Mama Tried':'palladium-1977','El Paso':'red-rocks-1978','Not Fade Away':'buffalo-1977'}[match['title']]
        match.update(id=match['id']+'--'+suffix,track=item['track'],archive=item['archive'],
                     metadata_file=item['archive']+'-metadata.json',
                     note='Different concert/arrangement; chart vocabulary proxy, not musician-verified labels.')
        extra.append(match)
    audit.CASES=extra;audit.OUTPUT=ROOT/'runs/robustness/live-extra-v1'
    audit.OUTPUT.mkdir(parents=True,exist_ok=True);audit.prepare()
    new_manifest=json.loads((audit.OUTPUT/'manifest.json').read_text())
    old_manifest=json.loads((original/'manifest.json').read_text())
    OUTPUT.mkdir(parents=True,exist_ok=True)
    combined=[]
    for directory,manifest,seen in [(original,old_manifest,True),(audit.OUTPUT,new_manifest,False)]:
        for row in manifest['cases']:
            for name in (row['audio'],row['proxy']):shutil.copy2(directory/name,OUTPUT/name)
            row=copy.deepcopy(row);row['previously_inspected']=seen;combined.append(row)
    audit.save(OUTPUT/'manifest.json',dict(parameters=audit.PARAMETERS,cases=combined,
        created_unix=time.time(),candidate_outputs_used=False,independent_concerts=4,
        independent_songs=3,performance_error_free_verified=False,human_timed_ground_truth=False,
        use='diagnostic only, not checkpoint selection or certified live accuracy'))
    print('Frozen six clips / four concerts',flush=True)


def infer():
    audit.OUTPUT=OUTPUT;m=audit.check_manifest()
    models_root=ROOT/'runs/robustness/large-models-v1'
    completion=json.loads((models_root/'training-complete.json').read_text())
    native=Native(0)
    models={'C0':ToneModel(native.net.chordfor.conformer_layers[-1],native.head,'C0').cuda().eval()}
    for run in completion['runs']:
        p=models_root/run['checkpoint'].replace('\\','/')
        if audit.digest(p)!=run['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
        state=torch.load(p,map_location='cuda',weights_only=True)
        if state['encoder_sha256']!=native.sha256 or state['feature_schema']!=TONE_SCHEMA:
            raise ValueError('Wrong native encoder')
        model=ToneModel(native.net.chordfor.conformer_layers[-1],native.head,run['method']).cuda().eval()
        model.load_state_dict(state['state'],strict=True)
        models[run['method']+'_'+str(run['seed'])]=model
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        decoder=XHMMDecoder(template_file='data/full_chord_list.txt')
    records=[]
    for row in m['cases']:
        x,duration=native.cqt(OUTPUT/row['audio']);parts={name:[] for name in models}
        started=time.monotonic()
        with torch.no_grad():
            for start in range(0,len(x),1200):
                end=min(len(x),start+1200);left=max(0,start-100);right=min(len(x),end+100)
                prefix=torch.as_tensor(native.prefix(x[left:right]),device='cuda')[None]
                statistics=tone_statistics(torch.as_tensor(x[left:right],device='cuda')[None])
                for name,model in models.items():
                    parts[name].append(model(prefix,statistics)[0,start-left:end-left])
        proxy=json.loads((OUTPUT/row['proxy']).read_text())
        times=np.arange(int(np.ceil(duration/.1))+1)*.1;weights=np.clip(duration-times,0.,.1)
        reference=audit.labels_at(proxy['scored_reference'],times).tolist()
        for name in models:
            logits=torch.cat(parts[name]);probs=[p.softmax(-1).cpu().numpy() for p in logits.split(SIZES,-1)]
            labels=decoder.decode([np.maximum(p,1e-8) for p in probs],np.ones(len(probs[0]),dtype=int))
            chords=audit.intervals(labels,HOP/SR,duration)
            estimated=audit.labels_at(chords,times).tolist()
            scores=chord_scores(reference,estimated,weights)
            records.append(dict(song=row['id'],title=row['title'],source_url=row['source_url'],
                method=name,previously_inspected=row['previously_inspected'],scores=scores))
            audit.save(OUTPUT/'predictions'/name/(row['id']+'.json'),dict(duration=duration,chords=chords,
                manifest_sha256=audit.digest(OUTPUT/'manifest.json'),engine=name))
        print('LIVE',row['id'],round(time.monotonic()-started,1),'seconds',flush=True)
    audit.save(OUTPUT/'report.json',dict(records=records,metric_type='weak_reference_agreement_NOT_accuracy',
        manifest_sha256=audit.digest(OUTPUT/'manifest.json'),
        training_complete_sha256=audit.digest(models_root/'training-complete.json'),
        clips=6,concerts=4,songs=3,input_seconds=720,human_ground_truth=False,
        performance_error_free_verified=False,used_for_training_or_checkpoint_selection=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['prepare','infer']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:infer()
