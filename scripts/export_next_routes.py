"""Export the completed two-route experiment without audio or training weights."""
import json
from pathlib import Path
import shutil
from training.robustness.native import ROOT
from training.robustness.next_data import OUT,save,sha


def main():
    target=ROOT/'model_artifacts/remix-tone-routes-v1';target.mkdir(parents=True,exist_ok=True)
    names=['protocol.json','separator.json','tone-training.json','tone-test.json',
        'remix-training.json','frequency_plain-training.json','frequency_tone-training.json',
        'remix-test.json','frequency-test.json','live-test.json']
    for name in names:
        data=json.loads((OUT/name).read_text())
        data['source_run_report_sha256']=sha(OUT/name)
        # Keep aggregate results; detailed per-view scores remain in the local run.
        if 'details' in data:data.pop('details')
        if name=='remix-test.json':
            data['summary']={key.replace(' / microphone',' / microphone_with_synthetic_percussion_noise')
                if key.endswith(' / microphone') else key:value for key,value in data['summary'].items()}
            data['input_scope']='first segment only; microphone condition includes synthetic percussion and white noise'
        save(target/name,data)
    for name in ['protocol.json','manifest.json']:
        shutil.copy2(ROOT/'datasets/robustness/egdb'/name,target/('egdb-'+name))
    smoke=[]
    for name in ['user-frequency.json','user-remix.json']:
        result=json.loads((OUT/name).read_text());cursor=0.
        for chord in result['chords']:
            if abs(chord['start']-cursor)>.002 or chord['end']<=chord['start']:
                raise ValueError('Smoke prediction contains invalid timing')
            cursor=chord['end']
        if abs(cursor-result['duration'])>.002:raise ValueError('Smoke prediction ended early')
        smoke.append(dict(engine=result['engine'],duration=result['duration'],
            intervals=len(result['chords']),continuous_complete=True,elapsed_seconds=result['elapsed_seconds']))
    save(target/'full-audio-smoke.json',smoke)
    files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in (OUT/'models').glob('*.pt')}
    save(target/'checkpoints.json',dict(weights=files,weights_location='runs/robustness/routes-v1/models',
        official_Ti_hFT=False,production_model_changed=False))
    live=json.loads((OUT/'live-test.json').read_text());totals={}
    for method in sorted({r['method'] for r in live['records']}):
        selected=[r['scores']['majmin'] for r in live['records'] if r['method']==method]
        seconds=sum(r['evaluated_seconds'] for r in selected)
        totals[method]=dict(weak_reference_agreement=sum(r['correct_seconds'] for r in selected)/seconds,
            eligible_seconds=seconds)
    save(target/'live-summary.json',dict(summary=totals,metric='weak reference NOT ground truth accuracy',
        six_clips_four_concerts=True,used_for_training_or_selection=False))
    print('LIVE',json.dumps(totals),flush=True)
    print('Exported',len(list(target.glob('*.json'))),'JSON files',flush=True)


if __name__=='__main__':main()
