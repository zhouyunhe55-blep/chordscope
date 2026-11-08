"""RWC-Pop, GuitarSet and JazzSAMBA adapters. Preserve source evidence."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import zipfile
import soundfile as sf
from .vocabulary import encode,VERSION,IGNORE,QUALITIES

SCHEMA='chordscope-training-v1'
KNOWN_BAD_GUITAR={'04_Jazz1-200-B_comp','04_BN3-154-E_comp'}


def digest(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def clean_intervals(events,duration,notation):
    cleaned=[];issues=[];adjustments=[];high=0.0
    for i,event in enumerate(events):
        start,end=event['start'],event['end'];raw=event['raw_label']
        if not all(isinstance(t,(int,float)) and not isinstance(t,bool) and math.isfinite(t) for t in (start,end)):
            issues.append(dict(row=i+1,reason='non_finite_time'));continue
        if start<0 or end<=start or start<high-1e-7:
            issues.append(dict(row=i+1,reason='invalid_or_overlapping_time',start=start,end=end))
        high=max(high,end)
        if end>duration:
            excess=end-duration
            if excess<=1e-4 or (raw.strip()=='N' and excess<=3.0):
                adjustments.append(dict(row=i+1,reason='rounding_snap' if excess<=1e-4 else 'terminal_no_chord_trim',source_start=start,source_end=end,new_end=duration))
                end=duration
            else:issues.append(dict(row=i+1,reason='non_silence_or_large_overrun',start=start,end=end))
        if start>=duration and raw.strip()=='N' and start<=duration+3 and event['end']<=duration+3:
            continue
        if start>=end:continue
        encoded=encode(raw,notation)
        cleaned.append(dict(start=start,end=end,source_start=event['start'],source_end=event['end'],source_row=i+1,**encoded))
    # Enforce strict scoreable order after any sub-sample rounding corrections.
    for a,b in zip(cleaned,cleaned[1:]):
        if b['start']<a['end']:issues.append(dict(reason='overlap_after_normalization'))
    return cleaned,issues,adjustments


def assign_splits(records,seed=1738):
    """Freeze source splits; otherwise partition entire leakage groups."""
    groups=defaultdict(set)
    for row in records:
        if row['dataset']!='JazzSAMBA':groups[row['dataset']].add(row['group_id'])
    assigned={}
    for dataset,identities in sorted(groups.items()):
        identities=sorted(identities);random.Random(f'{seed}:{dataset}').shuffle(identities)
        n=len(identities)
        if n<3:raise ValueError('At least three groups needed for train/val/test')
        nval=max(1,round(n*.15));ntest=max(1,round(n*.15))
        for i,identity in enumerate(identities):
            assigned[identity]='val' if i<nval else 'test' if i<nval+ntest else 'train'
    for row in records:
        if row['dataset']!='JazzSAMBA':row['split']=assigned[row['group_id']]
    by_group=defaultdict(set);by_audio=defaultdict(set)
    for row in records:
        by_group[row['group_id']].add(row['split']);by_audio[row['audio_sha256']].add(row['split'])
    if any(len(x)>1 for x in [*by_group.values(),*by_audio.values()]):raise ValueError('Group/audio leakage detected')


def inspect_record(root,audio,dataset,recording_id,group_id,style,events,source,notation,**extra):
    info=sf.info(str(audio));duration=info.duration
    chords,issues,adjustments=clean_intervals(events,duration,notation)
    if extra.get('known_timing_issue'):issues.append(dict(reason='published_known_timing_issue'))
    expected=extra.get('metadata_duration')
    if expected is not None and abs(expected-duration)>.001:issues.append(dict(reason='audio_version_duration_mismatch',metadata_duration=expected,audio_duration=duration))
    if not chords or not any(c['root_target']!=IGNORE for c in chords):issues.append(dict(reason='no_trainable_reference'))
    return dict(schema_version=SCHEMA,vocabulary_version=VERSION,dataset=dataset,recording_id=recording_id,group_id=group_id,
                style=style,audio=str(audio.relative_to(root)),audio_sha256=digest(audio),duration=duration,
                sample_rate=info.samplerate,channels=info.channels,intervals=chords,issues=issues,adjustments=adjustments,
                source_reference=source,reference_origin='published_dataset',human_reviewed_locally=False,
                alignment_status='source_id_and_duration_checked_not_listener_audited',training_ready=not issues,**extra)


def rwc_records(root):
    base=root/'supplemental/rwc-curated';meta=root/'supplemental/rwc-metadata.csv'
    metadata={r['RWCID']:r for r in csv.DictReader(meta.open(),delimiter=';')}
    revision=(root/'supplemental/rwc-curated-commit.txt').read_text().strip()
    files=sorted((base/'01_annotations_preprocessed/chords/RWC-P').glob('*.csv'))
    if len(files)!=100:raise ValueError('Expected 100 curated RWC-P references')
    for label in files:
        rid=label.stem;audio=root/'prepared/RWC_OpenAccess_WAV/RWC-P'/(rid+'.wav')
        events=[dict(start=float(e['t_start']),end=float(e['t_end']),raw_label=e['chord']) for e in csv.DictReader(label.open(),delimiter=';')]
        m=metadata[rid]
        yield inspect_record(root,audio,'RWC-Pop',rid,'RWC-Pop:'+rid,'popular',events,
                             dict(path=str(label.relative_to(root)),sha256=digest(label),revision=revision,audio_version='zenodo:17177919',metadata_sha256=digest(meta)),
                             'harte',genre_source=dict(main=m['GenreMain'],sub=m['GenreSub']),metadata_duration=float(m['duration']))


def guitar_records(root,staging,output):
    base=root/'supplemental/guitarset'
    meta=json.loads((root/'supplemental/guitarset-metadata-probe.json').read_text())
    for name in ('annotation.zip','audio_mono-mic.zip'):
        item=next(x for x in meta['files'] if x['key']==name)
        p=base/name
        if Path(str(p)+'.aria2').exists() or p.stat().st_size!=item['size'] or 'md5:'+digest(p,'md5')!=item['checksum']:
            raise ValueError('GuitarSet archive incomplete or checksum failed: '+name)
    with zipfile.ZipFile(base/'annotation.zip') as az,zipfile.ZipFile(base/'audio_mono-mic.zip') as wz:
        for name in sorted(az.namelist()):
            match=re.fullmatch(r'(\d+)_(Rock|Jazz)([123])-([0-9]+)-(.+)_(comp|solo)\.jams',Path(name).name)
            if not match:continue
            rid=Path(name).stem;blob=az.read(name);obj=json.loads(blob)
            # Do not select by annotation position; require published performed provenance.
            performed=[a for a in obj['annotations'] if a['namespace']=='chord' and a.get('annotation_metadata',{}).get('data_source')=='Semi-automatic chord transcription with manual verification']
            if len(performed)!=1:raise ValueError('Ambiguous performed reference: '+rid)
            events=[dict(start=e['time'],end=e['time']+e['duration'],raw_label=e['value']) for e in performed[0]['data']]
            audio_name=rid+'_mic.wav';temp_audio=staging/'audio/guitarset'/audio_name
            temp_audio.parent.mkdir(parents=True,exist_ok=True)
            with wz.open(audio_name) as source,temp_audio.open('wb') as target:shutil.copyfileobj(source,target)
            # Manifest paths use final destination, not the temporary build directory.
            row=inspect_record(root,temp_audio,'GuitarSet',rid,'GuitarSet:progression:'+match[3],match[2].lower(),events,
                               dict(archive=str((base/'annotation.zip').relative_to(root)),member=name,sha256=hashlib.sha256(blob).hexdigest(),audio_version='zenodo:3371780:v1.1.0',annotation_layer='performed'),
                               'harte',known_timing_issue=rid in KNOWN_BAD_GUITAR,performer=match[1],lead_sheet=rid.split('_')[1],
                               metadata_duration=float(obj['file_metadata']['duration']))
            row['audio']=str((output/'audio/guitarset'/audio_name).relative_to(root))
            yield row


def jazz_records(root):
    for line in (root/'manifests/recordings.jsonl').read_text().splitlines():
        source=json.loads(line)
        if source['dataset']!='JazzSAMBA-sync':continue
        p=root/source['annotation'];events=json.loads(p.read_text())
        yield inspect_record(root,root/source['audio'],'JazzSAMBA',source['recording_id'],'JazzSAMBA:'+source['work_id'],'jazz',events,
                             dict(path=source['annotation'],sha256=digest(p),audio_version='zenodo:22943963:sync-preferred'),
                             'jazzsamba',split=source['split'])


def build(root,output,seed):
    root=root.resolve();output=output.resolve()
    if not output.is_relative_to(root) or output==root or any(output.is_relative_to(root/p) for p in ('prepared','supplemental','manifests')):
        raise ValueError('Choose a derived output directory inside the dataset root')
    if output.exists():raise ValueError('Output already exists; choose a new output version')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.unified-build-',dir=root) as tmp:
        staging=Path(tmp)
        rows=[*rwc_records(root),*guitar_records(root,staging,output),*jazz_records(root)]
        assign_splits(rows,seed)
        # A duplicated ID is always an error even if it hashes into the same partition.
        if len({(r['dataset'],r['recording_id']) for r in rows})!=len(rows):raise ValueError('Duplicate recording ID')
        inventory={};losses=Counter();stats=defaultdict(Counter)
        for row in rows:
            stats[row['dataset']]['recordings']+=1
            stats[row['dataset']]['ready' if row['training_ready'] else 'quarantined']+=1
            stats[row['dataset']]['split_'+row['split']]+=1
            for e in row['intervals']:
                seconds=e['end']-e['start'];entry=inventory.setdefault(row['dataset']+'|'+e['raw_label'],dict(dataset=row['dataset'],raw_label=e['raw_label'],rows=0,seconds=0,canonical=e))
                entry['rows']+=1;entry['seconds']+=seconds
                if row['training_ready']:
                    stats[row['dataset']]['annotated_seconds']+=seconds
                    if e['root_target']!=IGNORE:stats[row['dataset']]['root_supervised_seconds']+=seconds
                    if e['quality_target']!=IGNORE:stats[row['dataset']]['family_supervised_seconds']+=seconds
                    for loss in e['losses']:losses[loss]+=seconds
        for split in ('train','val','test'):
            selected=[r for r in rows if r['split']==split and r['training_ready']]
            (staging/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in selected))
        write(staging/'quarantine.json',[r for r in rows if not r['training_ready']])
        write(staging/'label_inventory.json',list(inventory.values()))
        metadata=dict(schema_version=SCHEMA,vocabulary_version=VERSION,seed=seed,data_root=str(root),qualities=QUALITIES,
                      split_policy='JazzSAMBA official; RWC grouped by recording; GuitarSet grouped across style/tempo/key/performer/take by progression family',
                      source_counts=dict(stats),projection_loss_seconds=dict(losses),
                      warnings=['RWC-Pop is auxiliary popular music, not rock ground truth.','Source references reused without new annotation; not claimed locally human reviewed.','GuitarSet has three progression groups; one per split. This is a strict structural split, not a standard published benchmark.','Root/family baseline does not predict bass, extensions or omissions; exact pitchsets and source symbols retained.','Source ID/duration checks do not certify every musical boundary.'])
        write(staging/'metadata.json',metadata)
        shutil.move(str(staging),str(output))
    print(json.dumps(metadata,ensure_ascii=False));return metadata


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--seed',type=int,default=1738);a=p.parse_args()
    build(a.root,a.output or a.root/'unified-v1',a.seed)

if __name__=='__main__':main()
