"""Separate real-tone diagnostics, labeled chord tests and weak live references."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import time
import librosa
import numpy as np
import soundfile as sf
import torch
from training.robustness.native import Native,ROOT,HOP,SR,vendor_context
from training.robustness.next_models import (SCHEMA,SpectralRemixer,LearnedToneEncoder,
    ToneFrequencyAdapter,native_db)
from training.robustness.next_data import OUT,save,sha,mel,separator_model,complex_views
from training.robustness.next_train import embed_tone
from .metrics import frame_reference,chord_scores,boundaries,aggregate
from .live_audit import labels_at,intervals


def load_model(name,native):
    state=torch.load(OUT/'models'/(name+'.pt'),map_location='cuda',weights_only=True)
    if state['schema']!=SCHEMA or state['encoder_sha256']!=native.sha256:raise ValueError('Wrong route checkpoint')
    if name!='remix' and state['tone_encoder_sha256']!=sha(OUT/'models/tone-encoder.pt'):
        raise ValueError('Tone encoder changed after adapter training')
    model=SpectralRemixer() if name=='remix' else ToneFrequencyAdapter(name=='frequency_tone')
    model=model.cuda().eval();model.load_state_dict(state['state'],strict=True)
    return model


def tone_encoder():
    state=torch.load(OUT/'models/tone-encoder.pt',map_location='cuda',weights_only=True)
    model=LearnedToneEncoder().cuda().eval();model.load_state_dict(state['state']);return model


def tone_test():
    model=tone_encoder();directory=OUT/'tone-data'
    rows=[r for r in json.loads((directory/'manifest.json').read_text()) if r['split']=='test']
    learned=[];baseline=[]
    for row in rows:
        x=np.load(directory/row['feature'])
        learned.append(embed_tone(model,x).cpu().numpy())
        v=np.concatenate([x.mean(1),x.std(1)]);baseline.append(v/max(np.linalg.norm(v),1e-9))
    result={}
    for name,vectors in [('spectral_statistics',baseline),('learned_encoder',learned)]:
        vectors=np.stack(vectors);similarity=vectors@vectors.T
        # No same-content match is permitted, including other amp versions.
        for i,r in enumerate(rows):
            similarity[i,[j for j,s in enumerate(rows) if r['content']==s['content']]]=-np.inf
        ids=similarity.argmax(1)
        correct=np.array([r['preset']==rows[j]['preset'] for r,j in zip(rows,ids)])
        result[name]={domain:dict(queries=sum(r['domain']==domain for r in rows),
            top1_same_preset=float(correct[[r['domain']==domain for r in rows]].mean()))
            for domain in sorted({r['domain'] for r in rows})}
    save(OUT/'tone-test.json',dict(task='different-content tone retrieval, NOT chord accuracy',
        results=result,queries=len(rows),candidate_presets=len({r['preset'] for r in rows}),
        held_out_content_ids=sorted({r['content'] for r in rows}),
        encoder_sha256=sha(OUT/'models/tone-encoder.pt'),
        limitation='small fixed subset, preset identification does not prove harmonic robustness'))
    print(json.dumps(result),flush=True)


def decoder():
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        return XHMMDecoder(template_file='data/full_chord_list.txt')


def decode(native,dec,features):
    parts=[[] for _ in range(6)]
    with torch.no_grad():
        for start in range(0,len(features),1200):
            end=min(len(features),start+1200);left=max(0,start-100);right=min(len(features),end+100)
            for i,logits in enumerate(native.net(features[None,left:right])):
                parts[i].append(logits[start-left:end-left].softmax(-1).cpu().numpy())
    probabilities=[np.concatenate(p) for p in parts]
    return dec.decode([np.maximum(p,1e-8) for p in probabilities],np.ones(len(features),dtype=int))


def score_record(native,row,labels):
    reference,weights=frame_reference(row['reference'],len(labels),row['duration'])
    scores=chord_scores(reference,labels,weights)
    @lru_cache(maxsize=1024)
    def structure(label):
        if label=='X':return None
        try:
            a=tuple(native.chord(label).to_numpy().astype(int))
            return None if label!='N' and -2 in a else a
        except Exception:return None
    known=np.array(reference)!='X'
    correct=np.array([structure(r) is not None and structure(r)==structure(e) for r,e in zip(reference,labels)])
    seconds=float(weights[known].sum());matched=float(weights[known&correct].sum())
    scores['full_structure']=dict(accuracy=matched/seconds if seconds else None,
        evaluated_seconds=seconds,correct_seconds=matched)
    return dict(group_id=row['group_id'],recording_id=row['recording_id'],
        performance_id=row['performance_id'],condition=row['condition'],scores=scores,
        boundaries={str(t):boundaries(reference,labels,row['reference'],t) for t in (.1,.3)})


def evaluate(route):
    native=Native(0);dec=decoder();grouped=defaultdict(list);details=[]
    folder=OUT/('remix-data' if route=='remix' else 'frequency-data')
    rows=[r for r in json.loads((folder/'manifest.json').read_text()) if r['split']=='test']
    names=['remix'] if route=='remix' else ['frequency_plain','frequency_tone']
    models={name:load_model(name,native) for name in names}
    for i,row in enumerate(rows):
        if route=='remix':
            with np.load(folder/row['cache']) as z:spectrum=torch.from_numpy(z['spectrum'].copy()).cuda()
            with torch.no_grad():
                features={'C0':native_db(spectrum[0]),
                    'fixed_remix':models['remix'](spectrum,torch.tensor([1.1,.6,1.25,.6],device='cuda'))[0],
                    'learned_remix':models['remix'](spectrum)[0]}
        else:
            with np.load(ROOT/'runs/robustness/large-cache-v1'/row['cache']) as z:
                cqt=torch.from_numpy(z['cqt'].copy()).cuda()
            embedding=torch.as_tensor(np.load(folder/row['tone']),device='cuda')
            with torch.no_grad():features={'C0':cqt,**{n:m(cqt,embedding) for n,m in models.items()}}
        for name,x in features.items():
            scoring_row=dict(row)
            if route=='remix' and row['condition']=='microphone':
                scoring_row['condition']='microphone_with_synthetic_percussion_noise'
            labels=decode(native,dec,x);record=score_record(native,scoring_row,labels);record['method']=name
            details.append(record);grouped[name+' / '+scoring_row['condition']].append(record)
        if (i+1)%20==0 or i+1==len(rows):print(route,i+1,'/',len(rows),flush=True)
    save(OUT/(route+'-test.json'),dict(summary={k:aggregate(v) for k,v in grouped.items()},
        details=details,test_views=len(rows),quality='experimental_not_promoted',
        limitation='reused GuitarSet development protocol; synthetic percussion is not real audience',
        backbone='frozen ChordFormer fold0, all methods use the same front end and labels'))


def live():
    native=Native(0);dec=decoder();encoder=tone_encoder()
    models={name:load_model(name,native) for name in ['remix','frequency_plain','frequency_tone']}
    separator,_=separator_model()
    source=ROOT/'runs/robustness/large-live-v1';manifest=json.loads((source/'manifest.json').read_text())
    cache=OUT/'live-cache';cache.mkdir(exist_ok=True);records=[]
    for row in manifest['cases']:
        x,sr=sf.read(source/row['audio'],dtype='float32',always_2d=True)
        path=cache/(row['id']+'.npz')
        if not path.exists():
            z,tuning=complex_views(x,sr,separator);embedding=embed_tone(encoder,mel(x,sr)).cpu().numpy()
            np.savez_compressed(path,spectrum=z,tone=embedding)
        with np.load(path) as z:
            spectrum=torch.from_numpy(z['spectrum'].copy()).cuda();embedding=torch.from_numpy(z['tone'].copy()).cuda()
        with torch.no_grad():
            cqt=native_db(spectrum[0]);remixed,gains=models['remix'](spectrum)
            variants={'C0':cqt,'learned_remix':remixed,
                'frequency_plain':models['frequency_plain'](cqt,embedding),
                'frequency_tone':models['frequency_tone'](cqt,embedding)}
        proxy=json.loads((source/row['proxy']).read_text());times=np.arange(0,row['duration'],.1)
        reference=labels_at(proxy['scored_reference'],times).tolist()
        for name,f in variants.items():
            labels=decode(native,dec,f);chords=intervals(labels,HOP/SR,row['duration'])
            estimated=labels_at(chords,times).tolist();scores=chord_scores(reference,estimated,np.full(len(times),.1))
            records.append(dict(song=row['id'],method=name,scores=scores,
                remix_gains=gains.cpu().tolist() if name=='learned_remix' else None))
            save(OUT/'live-predictions'/name/(row['id']+'.json'),dict(chords=chords,duration=row['duration']))
        print('Live',row['id'],flush=True)
    save(OUT/'live-test.json',dict(records=records,metric='weak-reference agreement, NOT accuracy',
        used_for_training_or_selection=False,performance_error_free_verified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['tone','remix','frequency','live']);a=p.parse_args()
    torch.set_num_threads(4)
    if a.stage=='tone':tone_test()
    elif a.stage=='live':live()
    else:evaluate(a.stage)
