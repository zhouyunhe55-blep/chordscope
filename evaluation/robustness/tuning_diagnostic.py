"""Control the CQT tuning kernel while keeping frozen interference waveforms."""
from collections import defaultdict
import json
import librosa
import numpy as np
import torch
from training.robustness.native import ROOT,Native,SR,HOP
from training.robustness.paired_data import MODELS,DATA
from training.robustness.paired_model import PairedChordModel
from training.robustness.next_data import save,sha
from .paired_run import model_probabilities
from .next_run import decoder,score_record
from .mix_diagnostic import OUT,CONDITIONS


def main():
    native=Native(0);dec=decoder();models={'C0':None};records=[];tunings=[]
    for run in json.loads((MODELS/'complete.json').read_text())['runs']:
        if run['method']!='supervised_pair':continue
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Weights changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        m=PairedChordModel(native.net.chordfor).cuda().eval();m.load_state_dict(state['state'])
        models['S1_'+str(run['seed'])]=m
    original=json.loads((OUT/'report.json').read_text())
    expected={(r['recording_id'],r['condition']):r['audio_sha256'] for r in original['records']}
    rows=[r for r in json.loads((DATA/'manifest.json').read_text()) if r['split']=='test']
    for row in rows:
        clean,_=librosa.load(OUT/'audio'/(row['id']+'--clean.wav'),sr=SR)
        fixed=float(librosa.estimate_tuning(y=clean,sr=SR,bins_per_octave=36))
        reference=[dict(start=r['start'],end=min(60.,r['end']),label=r['label']) for r in row['reference'] if r['start']<60]
        for condition in CONDITIONS:
            path=OUT/'audio'/(row['id']+'--'+condition+'.wav')
            if sha(path)!=expected[row['id'],condition]:raise ValueError('Diagnostic waveform changed')
            audio,_=librosa.load(path,sr=SR);automatic=float(librosa.estimate_tuning(y=audio,sr=SR,bins_per_octave=36))
            cqt=np.abs(librosa.hybrid_cqt(audio,sr=SR,hop_length=HOP,bins_per_octave=36,
                n_bins=288,fmin=librosa.note_to_hz('F#0'),tuning=fixed)).astype(np.float32)
            features=librosa.amplitude_to_db(cqt,ref=np.max).T[:,18:270].copy()
            if condition=='clean':
                native_features,_=native.cqt(path)
                if not np.allclose(features,native_features,atol=1e-5):raise ValueError('Explicit clean tuning differs from native features')
            tunings.append(dict(recording_id=row['id'],condition=condition,fixed_clean_tuning=fixed,
                automatic_tuning=automatic,units='fraction of one 36-bin/octave CQT bin'))
            for method,model in models.items():
                prob,_=model_probabilities(native,model,torch.from_numpy(features))
                labels=dec.decode([np.maximum(p,1e-8) for p in prob],np.ones(len(features),dtype=int))
                r=score_record(native,dict(recording_id=row['id'],performance_id=row['id'],group_id=row['quality'],
                    condition=condition,reference=reference,duration=60.),labels)
                r.pop('boundaries');r['method']=method;records.append(r)
            print('Fixed tuning',row['id'],condition,flush=True)
    grouped=defaultdict(list)
    for r in records:grouped[r['method']+' / '+r['condition']].append(r)
    summary={}
    for key,items in grouped.items():
        summary[key]={}
        for metric,value in items[0]['scores'].items():
            if 'correct_seconds' not in value:continue
            correct=sum(r['scores'][metric]['correct_seconds'] for r in items);seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
            summary[key][metric]=dict(accuracy=correct/seconds if seconds else None,correct_seconds=correct,evaluated_seconds=seconds)
    save(OUT/'tuning-audit.json',dict(summary=summary,records=records,tunings=tunings,
        source_report_sha256=sha(OUT/'report.json'),production_model_changed=False,
        interpretation='same waveforms and weights, CQT tuning fixed from clean reference audio',
        limitation='clean reference is available only in controlled diagnostics; not a deployable live tuning oracle'))


if __name__=='__main__':main()
