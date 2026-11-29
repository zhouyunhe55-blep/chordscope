"""Export controlled diagnostics and provisional data QA, with no media files."""
import json
import numpy as np
from training.robustness.native import ROOT
from training.robustness.paired_data import DATA
from training.robustness.next_data import save,sha


def main():
    source=ROOT/'runs/robustness/band-diagnostic-v1';pilot=ROOT/'runs/robustness/band-pilot-v1'
    target=ROOT/'model_artifacts/band-diagnostic-v1';target.mkdir(parents=True,exist_ok=True)
    summaries={}
    manifest={r['id']:r for r in json.loads((DATA/'manifest.json').read_text())}
    report=json.loads((source/'report.json').read_text());verified=set()
    for r in report['records']:
        original=manifest[r['recording_id']]
        if r['source_sha256']!=original['source_hashes']['directinput_Set1_'+original['quality']+'.wav']:
            raise ValueError('DI input differs from previously frozen source')
        audio=source/'audio'/(r['recording_id']+'--'+r['condition']+'.wav')
        if sha(audio)!=r['audio_sha256']:raise ValueError('Diagnostic waveform changed')
        verified.add(audio.name)
    for name in ['protocol.json','report.json','tuning-audit.json']:
        value=json.loads((source/name).read_text());value.pop('records',None)
        value['source_run_sha256']=sha(source/name);save(target/name,value)
        if 'summary' not in value:continue
        groups={}
        for key,metrics in value['summary'].items():
            method,condition=key.split(' / ');method='C0' if method=='C0' else 'S1'
            for metric,score in metrics.items():groups.setdefault((method,condition,metric),[]).append(score['accuracy'])
        summaries[name]={}
        for (method,condition,metric),scores in groups.items():
            summaries[name].setdefault(method+' / '+condition,{})[metric]=dict(
                mean=float(np.mean(scores)),std=float(np.std(scores)),minimum=min(scores),maximum=max(scores),seeds=len(scores))
    save(target/'seed-summary.json',summaries)
    rows=json.loads((pilot/'manifest.json').read_text());save(target/'pilot-manifest.json',rows)
    save(target/'pilot-protocol.json',json.loads((pilot/'protocol.json').read_text()))
    save(target/'pilot-summary.json',dict(compositions=len(rows),seconds=sum(r['duration'] for r in rows),
        provisional_chord_seconds=sum(r['eligible_seconds'] for r in rows),
        provisional_chord_events=sum(r['chord_events'] for r in rows),
        coverage=sum(r['eligible_seconds'] for r in rows)/sum(r['duration'] for r in rows),
        maximum_audio_sum_relative_residual=max(r['audio_sum_relative_residual'] for r in rows),
        reviewed_events=0,training_started=False,target_100_compositions_reached=False,
        status='small data/label feasibility prototype; NOT a human-verified chord dataset'))
    dataset=ROOT/'datasets/robustness/babyslakh'
    for name in ['audio-manifest.json','metadata-manifest.json']:
        value=json.loads((dataset/name).read_text())
        for row in value['files']:
            if sha(dataset/'subset'/row['name'])!=row['sha256']:raise ValueError('Downloaded source changed')
        save(target/('source-'+name),value)
    save(target/'verification.json',dict(diagnostic_audio_files_verified=len(verified),
        original_DI_hashes_match_v3=True,explicit_clean_tuning_matches_native_features_all_five_files=True,
        waveform_and_reference_duration_seconds=60,production_model_changed=False,
        gold_concert_annotations_created=False,
        remaining=['white-noise score improvement mechanism unresolved','independent human-reviewed concert labels',
            'larger composition-disjoint training data with suitable label supervision']))
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print(json.dumps(json.loads((target/'pilot-summary.json').read_text()),indent=2))


if __name__=='__main__':main()
