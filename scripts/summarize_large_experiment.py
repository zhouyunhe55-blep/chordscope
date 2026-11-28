"""Publish compact, auditable statistics, without copyrighted audio or weights."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import numpy as np

from training.robustness.native import ROOT
from evaluation.robustness.large_run import grouped_delta

OUT=ROOT/'model_artifacts/large-timbre-v1'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=ROOT/'runs/robustness/large-data-v1'
    model=ROOT/'runs/robustness/large-models-v1'
    evaluation=read(ROOT/'runs/robustness/large-evaluation-v1/report.json')
    live=read(ROOT/'runs/robustness/large-live-v1/report.json')
    live_manifest=read(ROOT/'runs/robustness/large-live-v1/manifest.json')
    for source,target in [(data/'protocol.json','protocol.json'),(data/'summary.json','dataset-summary.json'),
        (model/'training-complete.json','selected-checkpoints.json')]:shutil.copy2(source,OUT/target)
    histories=[]
    for path in sorted(model.glob('*/*-training.json')):histories.append(read(path))
    write('training-histories.json',histories)
    conditions=['clean','overdrive','room_noise','microphone','unseen_hardclip']
    statistics={};csv_rows=[]
    for condition in conditions:
        statistics[condition]={}
        for family in ['C0','C1','C2']:
            scores=[s for key,s in evaluation['summary'].items() if key.endswith(' / '+condition)
                and (key.split(' / ')[0]==family or key.startswith(family+'_'))]
            entry={}
            for metric in ['root','majmin','full_structure']:
                values=np.array([s[metric]['accuracy'] for s in scores])
                entry[metric]=dict(mean=float(values.mean()),
                    seed_std=float(values.std(ddof=1)) if len(values)>1 else 0.,
                    seeds=len(values),eligible_seconds_per_seed=scores[0][metric]['evaluated_seconds'])
                csv_rows.append(dict(condition=condition,family=family,metric=metric,**entry[metric]))
            statistics[condition][family]=entry
    write('condition-summary.json',statistics)
    with (OUT/'condition-summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    # Paired composition bootstrap of seed-mean changes, not treating views/seeds as new songs.
    folded=[]
    for record in evaluation['details']:
        copy=dict(record);copy['method']=record['method'].split('_')[0];folded.append(copy)
    deltas={}
    for condition in conditions:
        deltas[condition]={}
        for family in ['C1','C2']:
            deltas[condition][family]={}
            for metric in ['root','full_structure']:
                result=grouped_delta(folded,family,condition,metric)
                result['limitation']='five composition groups; seed-mean effect, not a claim about unseen performers or live music'
                deltas[condition][family][metric]=result
    write('paired-composition-deltas.json',deltas)
    group_results={key:[] for key in conditions}
    for condition in conditions:
        for group in evaluation['test_groups']:
            row=dict(group=group)
            for family in ['C0','C1','C2']:
                selected=[r for r in evaluation['details'] if r['condition']==condition and
                    r['group_id']==group and (r['method']==family or r['method'].startswith(family+'_'))]
                row[family]={}
                for metric in ['root','full_structure']:
                    row[family][metric]=sum(r['scores'][metric]['correct_seconds'] for r in selected)/sum(
                        r['scores'][metric]['evaluated_seconds'] for r in selected)
            group_results[condition].append(row)
    write('composition-summary.json',group_results)
    per_case=[]
    for case in live_manifest['cases']:
        row={k:case[k] for k in ['id','title','source_url','chart_url','previously_inspected','eligible_seconds']}
        for family in ['C0','C1','C2']:
            selected=[r for r in live['records'] if r['song']==case['id'] and
                (r['method']==family or r['method'].startswith(family+'_'))]
            values=np.array([r['scores']['majmin']['accuracy'] for r in selected])
            row[family]=dict(agreement_mean=float(values.mean()),
                seed_std=float(values.std(ddof=1)) if len(values)>1 else 0.)
        per_case.append(row)
    write('live-diagnostic.json',dict(metric='weak-reference agreement NOT accuracy',
        cases=per_case,clips=6,concerts=4,songs=3,input_seconds=720,
        eligible_seconds=sum(c['eligible_seconds'] for c in per_case),
        human_ground_truth=False,error_free_performance_verified=False,
        used_for_model_selection=False,raw=live))
    write('mama-diagnostic.json',read(ROOT/'runs/robustness/mama-diagnostic.json'))
    rows=[json.loads(s) for s in (data/'manifest.jsonl').read_text().splitlines()]
    performances={}
    for r in rows:
        if r['condition']!='clean':continue
        entry=performances.setdefault(r['performance_id'],dict(performance_id=r['performance_id'],
            group_id=r['group_id'],split=r['split'],clean_sha256=r['clean_sha256'],segments=0,seconds=0.))
        entry['segments']+=1;entry['seconds']+=r['duration']
    write('performance-inventory.json',list(performances.values()))
    pilot_path=ROOT/'runs/robustness/expanded-data/manifest.jsonl'
    if pilot_path.exists():
        old={r['recording_id']:r['split'] for r in
             (json.loads(s) for s in pilot_path.read_text().splitlines()) if r['condition']=='clean'}
        test={r['performance_id'] for r in rows if r['split']=='test'}
        overlaps={key:sorted(p for p in test if old.get(p)==key) for key in ('train','val','test')}
        novel=test-set(old)
        write('prior-pilot-overlap.json',dict(previous_pilot_roles=overlaps,
            new_performances_to_pilot=len(novel),entire_experiment_is_a_fresh_blind_test=False,
            current_training_started_from_original_weights=True,
            note='Post-hoc exposure audit; the main frozen test remains all 59 performances.'))
        sensitivity={}
        for condition in conditions:
            sensitivity[condition]={}
            for family in ['C0','C1','C2']:
                selected=[r for r in evaluation['details'] if r['performance_id'] in novel and
                    r['condition']==condition and (r['method']==family or r['method'].startswith(family+'_'))]
                sensitivity[condition][family]={metric:sum(r['scores'][metric]['correct_seconds'] for r in selected)/
                    sum(r['scores'][metric]['evaluated_seconds'] for r in selected)
                    for metric in ('root','full_structure')}
        write('new-performance-sensitivity.json',dict(post_hoc_sensitivity_not_preregistered_test=True,
            performances=len(novel),selection='Exclude every recording present anywhere in the earlier pilot',
            results=sensitivity))
    write('evaluation-provenance.json',{k:v for k,v in evaluation.items() if k not in
        ('summary','details','paired_delta_vs_C0')})
    write('readme.json',dict(audio_included=False,weights_included=False,
        references='GuitarSet CC BY 4.0, doi:10.5281/zenodo.3371780',
        note='Augmented/microphone views and segments do not increase independent composition count',
        runtime_reports='runs/robustness/large-evaluation-v1 and large-live-v1',production_changed=False))
    print('CONDITION / C0 full / C1 mean full / C2 mean full / C2 root',flush=True)
    for condition,items in statistics.items():
        print(condition,*[round(items[m]['full_structure']['mean']*100,2) for m in ['C0','C1','C2']],
            round(items['C2']['root']['mean']*100,2),flush=True)
    for condition in conditions:
        print('C2 FULL DELTA',condition,deltas[condition]['C2']['full_structure'],flush=True)


if __name__=='__main__':main()
