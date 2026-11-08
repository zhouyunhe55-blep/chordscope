"""Reuse existing JazzSAMBA training labels, keeping validation/test bytes unchanged."""
import argparse,csv,json,shutil,tempfile
from collections import Counter
from pathlib import Path
from .adapters import digest,inspect_record,write


def recover_zero_spans(row):
    issues=row.get('issues',[])
    if not issues or row.get('split')!='train' or row.get('dataset')!='JazzSAMBA':return None
    if any(e.get('reason')!='invalid_or_overlapping_time' or e.get('start')!=e.get('end') or not 0<=e.get('start',-1)<=row['duration'] for e in issues):return None
    # Adapter already excluded zero-span events. Require every retained positive interval to be valid.
    last=0
    for e in row['intervals']:
        if not 0<=e['start']<e['end']<=row['duration'] or e['start']<last:return None
        last=e['end']
    recovered=dict(row,issues=[],training_ready=True,repair_log=[dict(action='ignore_zero_duration_source_event',source_issue=e) for e in issues])
    return recovered



def recover_terminal_no_chord(row):
    issues=row.get('issues',[])
    if row.get('dataset')!='RWC-Pop' or row.get('split')!='train' or not issues:return None
    if any(e.get('reason')!='non_silence_or_large_overrun' for e in issues):return None
    intervals=[];repairs=[];last=0
    for event in row['intervals']:
        e=dict(event)
        if e['end']>row['duration']:
            if e['raw_label'].strip()!='N':return None
            repairs.append(dict(action='clip_terminal_no_chord_to_existing_audio',source_start=e['start'],source_end=e['end']))
            e['end']=row['duration']
            if e['start']>=row['duration']:continue
        if not 0<=e['start']<e['end']<=row['duration'] or e['start']<last:return None
        last=e['end'];intervals.append(e)
    if not repairs:return None
    return dict(row,intervals=intervals,issues=[],training_ready=True,repair_log=repairs)


def expand(data,output,include_alternates=True):
    data=Path(data).resolve();output=Path(output).resolve();meta=json.loads((data/'metadata.json').read_text());root=Path(meta['data_root']).resolve()
    if output.exists() or not output.is_relative_to(root) or output==root or output.is_relative_to(data):raise ValueError('Use a new derived directory inside data root')
    rows=[json.loads(s) for s in (data/'train.jsonl').read_text().splitlines() if s.strip()]
    quarantined=json.loads((data/'quarantine.json').read_text())
    jazz={r['group_id']:r for r in [*rows,*quarantined] if r['dataset']=='JazzSAMBA' and r['split']=='train'}
    report=dict(source_train_sha256=digest(data/'train.jsonl'),recovered_zero_span=[],recovered_tail_no_chord=[],added_alternates=[],skipped_alternates=[],validation_unchanged=True,test_unchanged=True,test_targets_used=False)
    audio_hashes={r['audio_sha256'] for r in rows}
    remaining=[]
    for row in quarantined:
        recovered=recover_zero_spans(row) or recover_terminal_no_chord(row)
        if recovered and recovered['audio_sha256'] not in audio_hashes:
            rows.append(recovered);audio_hashes.add(recovered['audio_sha256']);report['recovered_zero_span' if row['dataset']=='JazzSAMBA' else 'recovered_tail_no_chord'].append(row['recording_id'])
        else:remaining.append(row)
    if include_alternates:
        for group,source in sorted(jazz.items()):
            preferred=root/source['audio'];audio=preferred.parent.parent/'alternate/mixture.flac';label=audio.parent/'annotations/chords.csv'
            if not audio.exists() or not label.exists():
                report['skipped_alternates'].append(dict(group_id=group,reason='not_available'));continue
            events=[dict(start=float(e['start_time']),end=float(e['end_time']),raw_label=e['chord']) for e in csv.DictReader(label.open())]
            row=inspect_record(root,audio,'JazzSAMBA',source['recording_id'].replace('/preferred','/alternate'),group,'jazz',events,
                               dict(path=str(label.relative_to(root)),sha256=digest(label),audio_version='zenodo:22943963:sync-alternate'),'jazzsamba',split='train')
            if row['issues']:row=recover_zero_spans(row) or row
            if row['issues']:
                report['skipped_alternates'].append(dict(group_id=group,reason='timing_issue'));remaining.append(row);continue
            if row['audio_sha256'] in audio_hashes:
                report['skipped_alternates'].append(dict(group_id=group,reason='duplicate_audio'));continue
            audio_hashes.add(row['audio_sha256']);rows.append(row);report['added_alternates'].append(row['recording_id'])
    # Read held-out identity fields only for leakage checks, not target distributions or model selection.
    held=[]
    for split in ('val','test'):
        held.extend(json.loads(s) for s in (data/(split+'.jsonl')).read_text().splitlines() if s.strip())
    if {r['group_id'] for r in rows}&{r['group_id'] for r in held} or audio_hashes&{r['audio_sha256'] for r in held}:raise ValueError('Expansion leaks into held-out partitions')
    report.update(train_recordings=len(rows),unique_training_groups=len({r['group_id'] for r in rows}),jazz_training_groups=len({r['group_id'] for r in rows if r['dataset']=='JazzSAMBA'}),train_by_source=dict(Counter(r['dataset'] for r in rows)),validation_sha256=digest(data/'val.jsonl'),test_sha256=digest(data/'test.jsonl'))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.expanded-',dir=root) as tmp:
        stage=Path(tmp)
        (stage/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        for split in ('val','test'):shutil.copyfile(data/(split+'.jsonl'),stage/(split+'.jsonl'))
        counts={}
        for row in [*rows,*held,*remaining]:
            c=counts.setdefault(row['dataset'],Counter());c['recordings']+=1;c['ready' if row['training_ready'] else 'quarantined']+=1;c['split_'+row['split']]+=1
        write(stage/'metadata.json',dict(meta,source_counts=counts,base_source_counts=meta.get('source_counts'),expansion=report));write(stage/'quarantine.json',remaining);write(stage/'expansion.json',report)
        shutil.move(str(stage),str(output))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-alternates',action='store_true');a=p.parse_args()
    print(json.dumps(expand(a.data,a.output,not a.no_alternates)))

if __name__=='__main__':main()
