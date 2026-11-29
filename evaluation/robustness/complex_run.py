"""Sealed post-training tests: compatible synthetic labels and unchanged real refs."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import numpy as np
import torch
from training.robustness.native import ROOT,Native,HOP,SR,SIZES,vendor_context
from training.robustness.paired_model import PairedChordModel
from training.robustness.complex_catalog import OUT
from training.robustness.complex_data import DATA
from training.robustness.complex_train import MODELS
from training.robustness.next_data import save,sha
from .paired_run import model_probabilities
from .metrics import frame_reference


def load():
    complete=json.loads((MODELS/'complete.json').read_text());native=Native(0)
    if sha(OUT/'training-protocol.json')!=complete['training_protocol_sha256']:raise ValueError('Training selection changed')
    models={'C0':None}
    for run in complete['runs']:
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Checkpoint changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        if state['encoder_sha256']!=native.sha256 or state['training_protocol_sha256']!=complete['training_protocol_sha256']:
            raise ValueError('Wrong experimental weights')
        model=PairedChordModel(native.net.chordfor).cuda().eval();model.load_state_dict(state['state'])
        models[run['method']+'_'+str(run['seed'])]=model
    vp=json.loads((OUT/'vocabulary.json').read_text())
    if sha(OUT/'expanded-vocabulary.txt')!=vp['expanded_sha256']:raise ValueError('Expanded vocabulary changed')
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        original=XHMMDecoder(template_file='data/full_chord_list.txt')
        expanded=XHMMDecoder(template_file=str(OUT/'expanded-vocabulary.txt'))
    return native,models,original,expanded


def structures(native):
    @lru_cache(maxsize=8192)
    def get(label):
        if label=='X':return None
        try:
            a=tuple(int(v) for v in native.chord(label).to_numpy())
            if label=='N':return a
            encoded=(a[0],a[1]+1,*a[2:])
            return a if all(0<=v<n for v,n in zip(encoded,SIZES)) else None
        except Exception:return None
    return get


def measure(reference_sets,predictions,weights,get):
    c=Counter()
    for options,pred,w in zip(reference_sets,predictions,weights):
        if w<=0 or not options:continue
        arrays=[a for r in options if (a:=get(r)) is not None]
        if not arrays:continue
        estimated=get(pred);intended=arrays[0]
        complex_=any(v>0 for v in intended[2:]) and intended[0]>0
        category='complex' if complex_ else 'simple'
        c['seconds']+=w;c[category+'_seconds']+=w
        if estimated in arrays:c['compatible_correct_seconds']+=w;c[category+'_correct_seconds']+=w
        if estimated==intended:c['intended_exact_seconds']+=w
        if estimated is None:continue
        same=[a for a in arrays if a[0]==estimated[0]]
        if complex_ and estimated not in arrays and same and all(v==0 for v in estimated[2:]):c['triad_downgrade_seconds']+=w
        if not complex_ and any(v>0 for v in estimated[2:]):c['simple_false_extension_seconds']+=w
        for k,name in enumerate(['seventh','ninth','eleventh','thirteenth'],2):
            possible={a[k] for a in arrays}
            if len(possible)!=1:continue
            expected=next(iter(possible))
            if expected>0:
                c[name+'_positive_seconds']+=w
                if estimated[k]==expected:c[name+'_correct_seconds']+=w
                if estimated[k]==0:c[name+'_omission_seconds']+=w
            elif expected==0:
                c[name+'_negative_seconds']+=w
                if estimated[k]>0:c[name+'_false_positive_seconds']+=w
    return c


def rates(c):
    result=dict(c)
    for out,num,den in [('compatible_accuracy','compatible_correct_seconds','seconds'),
        ('intended_accuracy','intended_exact_seconds','seconds'),('complex_accuracy','complex_correct_seconds','complex_seconds'),
        ('simple_accuracy','simple_correct_seconds','simple_seconds'),('triad_downgrade_rate','triad_downgrade_seconds','complex_seconds'),
        ('simple_false_extension_rate','simple_false_extension_seconds','simple_seconds')]:
        result[out]=c[num]/c[den] if c[den] else None
    return result


def main(stage):
    native,models,original,expanded=load();get=structures(native)
    synthetic=stage in ('synth','omission')
    synthetic_dir=DATA if stage=='synth' else OUT/'omission-data'
    if synthetic:
        rows=[r for r in json.loads((synthetic_dir/'manifest.json').read_text()) if r['split']=='test']
    else:
        source=ROOT/'runs/robustness/large-cache-v1'
        rows=[json.loads(s) for s in (source/'manifest.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['split']=='test' and r['condition']=='clean']
    totals=defaultdict(Counter);family_totals=defaultdict(Counter)
    for index,row in enumerate(rows):
        path=(synthetic_dir if synthetic else source)/row['cache']
        if synthetic and sha(path)!=row['cache_sha256']:raise ValueError('Held-out synthetic data changed')
        with np.load(path) as z:x=torch.from_numpy(z['cqt'].copy())
        if x.ndim==2:x=x[None]
        for view,features in enumerate(x):
            count=len(features);times=np.arange(count)*HOP/SR
            if synthetic:
                event=row['events'][0];reference=[event['candidates'] if event['start']<=t<event['end'] else [] for t in times]
                # Preserve intended interpretation first, without eliminating compatible alternatives.
                reference=[[event['intended']]+[s for s in r if s!=event['intended']] if r else [] for r in reference]
            else:
                labels,weights=frame_reference(row['reference'],count,row['duration'])
                reference=[[r] if r!='X' else [] for r in labels]
            weights=np.maximum(0,np.minimum(HOP/SR,row['duration']-times))
            for method,model in models.items():
                prob,_=model_probabilities(native,model,features);safe=[np.maximum(p,1e-8) for p in prob]
                decoders=[('original',original),('expanded',expanded)] if method=='C0' else [('expanded',expanded)]
                for name,dec in decoders:
                    predicted=dec.decode(safe,np.ones(count,dtype=int));key=method+' / '+name
                    result=measure(reference,predicted,weights,get);totals[key].update(result)
                    if synthetic:family_totals[key+' / '+row['family']].update(result)
        if (index+1)%12==0 or index+1==len(rows):
            print(stage,'evaluated',index+1,'/',len(rows),flush=True)
            save(OUT/(stage+'-test-progress.json'),dict(completed=index+1,total=len(rows),summary={k:rates(v) for k,v in totals.items()}))
    save(OUT/(stage+'-test.json'),dict(summary={k:rates(v) for k,v in totals.items()},
        families={k:rates(v) for k,v in family_totals.items()},files=len(rows),
        selected_checkpoints_sha256=sha(MODELS/'complete.json'),production_model_changed=False,
        reference_policy=('intended omitted-fifth interpretation plus original compatible aliases and exact observed pitch-set alternatives' if stage=='omission' else
            'intended plus compatible exact MIDI pitch-set aliases; first event only') if synthetic else 'unchanged representable GuitarSet refs; reused development split',
        limitations=['no human-verified concert gold','synthetic grammar and one SoundFont do not establish real-world accuracy',
            'singlefold controlled comparison; C0 is not the fivefold production baseline',
            'no seed chosen based on these test results']))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['synth','omission','guitar']);main(p.parse_args().stage)
