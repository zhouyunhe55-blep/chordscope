"""Publish auditable metrics and provenance, excluding audio, MIDI and weights."""
import json
import shutil
import numpy as np
from training.robustness.native import ROOT
from training.robustness.paired_data import OUT,MODELS,DATA
from training.robustness.next_data import save,sha


def main():
    target=ROOT/'model_artifacts/paired-harmony-v3';target.mkdir(parents=True,exist_ok=True)
    names=['guitarset-diagnostic.json','paired-test-v3.json','clean-guard-v3.json','live-guard-v3.json',
        'paired-protocol-v3.json','training-protocol-v3.json','paired-annotation-quality-v3.json']
    for name in names:
        value=json.loads((OUT/name).read_text())
        if isinstance(value,dict):
            value.pop('details',None)
            if name=='clean-guard-v3.json':value.pop('records',None)
            value['source_run_report_sha256']=sha(OUT/name)
        save(target/name,value)
    complete=json.loads((MODELS/'complete.json').read_text());save(target/'checkpoints.json',complete)
    histories=[]
    for run in complete['runs']:
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Weights changed')
        histories.append(dict(method=run['method'],seed=run['seed'],history=json.loads(path.with_name(path.stem+'-training.json').read_text())))
    save(target/'training-histories.json',histories)
    source=ROOT/'datasets/robustness/guitar-techs'
    for name in ['paired-protocol.json','paired-manifest.json','room-manifest.json']:
        shutil.copy2(source/name,target/('source-'+name))
    save(target/'converted-manifest.json',json.loads((DATA/'manifest.json').read_text()))
    user=json.loads((OUT/'user-audio-v3.json').read_text())
    save(target/'full-audio-smoke.json',{k:v for k,v in user.items() if k!='chords'}|dict(intervals=len(user['chords']),continuous_complete=True))
    save(target/'manual-review-status.json',dict(tasks=24,reviewed=0,songs=3,concerts=4,
        status='pending; not ground truth',new_blind_dataset=False,
        location='runs/robustness/breakthrough-v1/manual-review/review.html'))
    tables={}
    for stage in ['paired-test','clean-guard','live-guard']:
        report=json.loads((OUT/(stage+'-v3.json')).read_text());summary=report['summary']
        groups={}
        for key,metrics in summary.items():
            method=key.split('__')[0]
            if method!='C0':method=method.rsplit('_',1)[0]
            suffix=key.split('__',1)[1]
            for metric,value in metrics.items():
                if value['accuracy'] is not None:groups.setdefault((method+'__'+suffix,metric),[]).append(value['accuracy'])
        tables[stage]={}
        for (method,metric),values in groups.items():
            tables[stage].setdefault(method,{})[metric]=dict(mean=float(np.mean(values)),
                standard_deviation=float(np.std(values)),minimum=min(values),maximum=max(values),runs=len(values))
    save(target/'seed-summary.json',tables)
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print(json.dumps(tables,indent=2))


if __name__=='__main__':main()
