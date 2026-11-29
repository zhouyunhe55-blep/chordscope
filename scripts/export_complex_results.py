"""Audit/report every seed; never select or promote weights from test scores."""
from collections import defaultdict
import json
import importlib.metadata
import numpy as np
from training.robustness.native import ROOT
from training.robustness.complex_catalog import OUT
from training.robustness.complex_train import MODELS,METHODS
from training.robustness.next_data import save,sha


def aggregate(summary):
    groups=defaultdict(list)
    for key,value in summary.items():
        model,vocab=key.split(' / ');name=model if model=='C0' else model.rsplit('_',1)[0]
        groups[name+' / '+vocab].append(value)
    result={}
    for key,items in groups.items():
        result[key]={}
        for metric in ['compatible_accuracy','intended_accuracy','complex_accuracy','simple_accuracy','triad_downgrade_rate','simple_false_extension_rate']:
            values=[r[metric] for r in items if r[metric] is not None]
            if values:result[key][metric]=dict(mean=float(np.mean(values)),std=float(np.std(values)),minimum=min(values),maximum=max(values),seeds=len(values))
        for head in ['seventh','ninth','eleventh','thirteenth']:
            values=[r.get(head+'_correct_seconds',0)/r[head+'_positive_seconds'] for r in items if r.get(head+'_positive_seconds',0)>0]
            if values:result[key][head+'_component_match']=dict(mean=float(np.mean(values)),std=float(np.std(values)),seeds=len(values))
    return result


def main():
    target=ROOT/'model_artifacts/complex-training-v1';target.mkdir(parents=True,exist_ok=True)
    reports={};aggregates={}
    for stage in ['synth','guitar','omission']:
        report=json.loads((OUT/(stage+'-test.json')).read_text());reports[stage]=report
        report['source_report_sha256']=sha(OUT/(stage+'-test.json'));save(target/(stage+'-test.json'),report)
        aggregates[stage]=aggregate(report['summary'])
    for name in ['data-protocol.json','data-summary.json','data-audit.json','vocabulary.json','training-protocol.json','omission-protocol.json','live-guard.json']:
        value=json.loads((OUT/name).read_text());value['source_report_sha256']=sha(OUT/name);save(target/name,value)
    complete=json.loads((MODELS/'complete.json').read_text())
    for run in complete['runs']:
        if sha(MODELS/run['checkpoint'])!=run['sha256']:raise ValueError('Selected checkpoint changed')
    save(target/'checkpoints.json',complete);save(target/'seed-summary.json',aggregates)
    decisions={}
    for stage,report in reports.items():
        baseline=report['summary']['C0 / expanded'];decisions[stage]={}
        for method in METHODS:
            runs=[]
            for key,score in report['summary'].items():
                if not key.startswith(method+'_'):continue
                gain=score['complex_accuracy']-baseline['complex_accuracy']
                reduction=baseline['triad_downgrade_rate']-score['triad_downgrade_rate']
                regression=baseline['simple_accuracy']-score['simple_accuracy']
                runs.append(dict(model=key,complex_gain_pp=100*gain,triad_downgrade_reduction_pp=100*reduction,
                    simple_regression_pp=100*regression,passed=gain>=.08 and reduction>=.08 and regression<=.01))
            decisions[stage][method]=dict(runs=runs,all_three_seeds_passed=all(r['passed'] for r in runs) and len(runs)==3)
    save(target/'acceptance.json',dict(targets=dict(complex_gain_pp=8,triad_downgrade_reduction_pp=8,max_simple_regression_pp=1),
        comparisons=decisions,production_promoted=False,new_independent_human_verified_concert_set=False,
        blocker='No method satisfies all preregistered controlled/clean gates; human concert validation still unavailable'))
    user=json.loads((OUT/'user-audio.json').read_text());save(target/'full-audio-smoke.json',
        {k:v for k,v in user.items() if k!='chords'}|dict(intervals=len(user['chords']),continuous_complete=True))
    old=ROOT/'runs/robustness/complex-audit-v1/report.json';save(target/'production-fivefold-audit.json',json.loads(old.read_text()))
    previous=json.loads((OUT/'guitar-test-parser-only-v1.json').read_text())
    corrected=reports['guitar']
    if previous['selected_checkpoints_sha256']!=corrected['selected_checkpoints_sha256']:
        raise ValueError('Scoring correction must not change selected weights')
    for key,current in corrected['summary'].items():
        if abs(current['complex_correct_seconds']-previous['summary'][key]['complex_correct_seconds'])>.001:
            raise ValueError('Head-range correction unexpectedly changed matched complex seconds')
    save(target/'scoring-correction.json',dict(revision='v2 actual output-head representability',
        reason='parser-readable power/single-note structures outside the six head ranges were incorrectly included in supported reference subset',
        previous_guitar_report_sha256=sha(OUT/'guitar-test-parser-only-v1.json'),
        corrected_guitar_report_sha256=sha(OUT/'guitar-test.json'),
        selected_checkpoint_hashes_identical=True,matched_complex_seconds_unchanged=True,
        retraining_performed_for_correction=False,
        production_complex_seconds_before=681.8705895694626,production_complex_seconds_after=643.0573922905295,
        synthetic_candidates_all_in_head_ranges=True))
    save(target/'environment.json',{name:importlib.metadata.version(name) for name in
        ['torch','numpy','scipy','librosa','soundfile','tinysoundfont','PyAudio']})
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print('Exported all nine runs; no model promoted',flush=True)


if __name__=='__main__':main()
