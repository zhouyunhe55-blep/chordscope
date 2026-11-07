"""Loss-aware CPU reference preparation. Does not manufacture reviewed truth."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.chords import normalize

VERSION = 'reference-processing-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Path escapes dataset root')
    return path


def canonical(raw):
    text = raw.strip()
    if text in ('N.C.', 'NC', 'N.C', 'N', 'X'):
        return 'N' if text != 'X' else 'X'
    match = re.fullmatch(r'([A-G][b#]?)(.*)', text)
    if not match:
        return None
    root, tail = match.groups()
    # 6/9 is a quality, not a slash-bass; unsupported until a shared vocabulary exists.
    if '6/9' in tail:
        return None
    tail = tail.replace('(', '').replace(')', '')
    if tail.startswith('-'):
        tail = 'min' + tail[1:]
    elif tail.startswith('M7'):
        tail = 'maj7' + tail[2:]
    elif tail.startswith('Maj'):
        tail = 'maj' + tail[3:]
    elif tail.startswith('o7'):
        tail = 'dim7' + tail[2:]
    elif tail == 'o':
        tail = 'dim'
    if tail == 'min7b5':
        tail = 'hdim7'
    return normalize(root + ':' + tail)


def convert(events, duration):
    chords, issues = [], []
    high_water = 0.0
    for index, event in enumerate(events):
        start, end = event.get('start'), event.get('end')
        reasons = []
        numeric = all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in (start, end))
        if not numeric:
            reasons.append('non_finite_time')
        else:
            if not 0 <= start < end <= duration:
                reasons.append('out_of_bounds_or_nonpositive')
            if start < high_water - 1e-6:
                reasons.append('overlap_or_out_of_order')
            high_water = max(high_water, end)
        if reasons:
            issues.append(dict(source_row=index+1, reasons=reasons, start=start, end=end))
        label = canonical(event['raw_label'])
        chords.append(dict(start=start, end=end, raw_label=event['raw_label'], label=label or 'X', parse_status='supported' if label is not None else 'unsupported', source_row=index+1, timing_valid=not reasons))
    return chords, issues


def crop(chords, start, end):
    result = []
    for chord in chords:
        a, b = chord['start'], chord['end']
        if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (a,b)) or b <= a:
            continue
        left, right = max(a, start), min(b, end)
        if left < right:
            result.append(dict(chord, start=left-start, end=right-start))
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def write_lines(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in records))
    temp.replace(path)


def balanced(clips, per_style):
    chosen = []
    for style in ('rock', 'jazz'):
        groups = defaultdict(list)
        for clip in clips:
            if clip['style'] != style or clip['review_status'] == 'timing_review_required':
                continue
            # Official held-out jazz validation/test never enters prompt-development pilot.
            if clip['split'] not in ('train', 'pilot_unassigned'):
                continue
            groups[(clip['dataset'],clip['work_id'])].append(clip)
        for items in groups.values():
            items.sort(key=lambda r:(r['recording_id'], r['start']))
        total = 0
        while total < per_style and any(groups.values()):
            for key in sorted(groups):
                if groups[key] and total < per_style:
                    chosen.append(groups[key].pop(0));total += 1
    return chosen


def process(root, output, per_style=15):
    root = root.resolve()
    output = output.resolve()
    if root.is_relative_to(output) or any(output.is_relative_to(root/name) for name in ('prepared', 'manifests')):
        raise ValueError('Output must not overwrite source data or manifests')
    manifest = root/'manifests/recordings.jsonl'
    plan = root/'manifests/clips.jsonl'
    records = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    clips = [json.loads(s) for s in plan.read_text().splitlines() if s.strip()]
    identities, partitions, converted, refs, inventory = {}, {}, {}, [], Counter()
    unsupported, anomalies, dependencies = Counter(), [], {}
    totals = Counter()
    for record in records:
        key = (record['dataset'],record['recording_id'])
        if key in identities:
            raise ValueError('Duplicate recording identity')
        work = (record['dataset'],record['work_id'])
        if work in partitions and partitions[work] != record['split']:
            raise ValueError('Work leaks across splits')
        partitions[work] = record['split'];identities[key] = record
        duration = record['duration']
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid recording duration')
        chords, issues = [], []
        source_hash = None
        if record['annotation']:
            path = inside(root,record['annotation'])
            source_hash = sha(path);dependencies[record['annotation']] = source_hash
            events = json.loads(path.read_text())
            chords, issues = convert(events, duration)
        for chord in chords:
            inventory[chord['raw_label']] += 1
            if chord['parse_status'] == 'unsupported': unsupported[chord['raw_label']] += 1
        status = 'needs_manual_annotation' if not record['annotation'] else 'timing_review_required' if issues else 'not_reviewed'
        for issue in issues: anomalies.append(dict(dataset=key[0],recording_id=key[1],**issue))
        mapped_seconds = sum(c['end']-c['start'] for c in chords if c['label'] != 'X') if not issues else 0
        annotated_seconds = sum(c['end']-c['start'] for c in chords) if not issues else 0
        reference = dict(schema_version='1.0',processing_version=VERSION,label_space='chordscope-canonical-v1',dataset=key[0],recording_id=key[1],duration=duration,source_annotation=record['annotation'],source_sha256=source_hash,review_status=status,eligible_for_formal_evaluation=False,chords=chords,timing_issues=issues,valid_annotated_seconds=annotated_seconds,mapped_seconds=mapped_seconds,unannotated_seconds=duration-annotated_seconds if not issues else None)
        converted[key] = reference
        file_id = hashlib.sha256('|'.join(key).encode()).hexdigest()[:24]
        path = output/'recordings'/(file_id+'.json')
        write_json(path, reference)
        refs.append(dict(record,annotation=str(path.resolve()),review_status=status,eligible_for_formal_evaluation=False))
        totals['valid_annotated_seconds'] += annotated_seconds
        totals['mapped_seconds'] += mapped_seconds
    clip_records = []
    seen = set()
    for clip in clips:
        key = (clip['dataset'],clip['recording_id'])
        record, reference = identities[key], converted[key]
        for field in ('work_id','split','audio','audio_sha256','style'):
            if clip[field] != record[field]: raise ValueError('Clip provenance mismatch: '+field)
        start, end = clip['start'],clip['end']
        if not all(isinstance(t,(float,int)) and not isinstance(t,bool) and math.isfinite(t) for t in (start,end)) or not 0 <= start < end <= record['duration']:
            raise ValueError('Invalid clip interval')
        identity = (key,start,end)
        if identity in seen: raise ValueError('Duplicate clip')
        seen.add(identity)
        file_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        target = output/'clips'/(file_id+'.json')
        local = crop(reference['chords'], start,end)
        safe = reference['review_status']=='not_reviewed'
        annotated = sum(c['end']-c['start'] for c in local) if safe else 0
        mapped = sum(c['end']-c['start'] for c in local if c['label']!='X') if safe else 0
        write_json(target,dict(schema_version='1.0',label_space=reference['label_space'],review_status=reference['review_status'],eligible_for_formal_evaluation=False,duration=end-start,source_start=start,source_end=end,recording_id=key[1],source_sha256=reference['source_sha256'],chords=local,quarantined=reference['review_status']=='timing_review_required',valid_annotated_seconds=annotated,mapped_seconds=mapped,unannotated_seconds=end-start-annotated if safe else None))
        clip_records.append(dict(clip,annotation=str(target.resolve()),review_status=reference['review_status'],eligible_for_formal_evaluation=False,valid_annotated_seconds=annotated,mapped_seconds=mapped))
    selected = balanced(clip_records,per_style)
    report = dict(processing_version=VERSION,input_manifest_sha256=sha(manifest),input_plan_sha256=sha(plan),annotation_sha256=dependencies,recordings=len(records),clips=len(clips),quarantined_recordings=sum(bool(r['timing_issues']) for r in converted.values()),timing_issues=anomalies,missing_reference_recordings=sum(r['source_annotation'] is None for r in converted.values()),raw_label_count=sum(inventory.values()),unique_raw_labels=len(inventory),unsupported_labels=dict(unsupported),unsupported_rows=sum(unsupported.values()),valid_annotated_seconds=totals['valid_annotated_seconds'],mapped_seconds=totals['mapped_seconds'],mapped_time_fraction=totals['mapped_seconds']/totals['valid_annotated_seconds'] if totals['valid_annotated_seconds'] else None,pilot_counts=dict(Counter(c['style'] for c in selected)),pilot_unique_works=dict(Counter(style for style, dataset,work in {(c['style'],c['dataset'],c['work_id']) for c in selected})),notes=['Not human reviewed. No formal evaluation eligibility granted.','Timing-affected recordings quarantined in full; original rows retained.','Unsupported labels preserved as raw_label and mapped to X; no chord-tone guessing.','Pilot uses train or pilot_unassigned only; not an independent test set.'])
    write_lines(output/'recordings.jsonl',refs)
    write_lines(output/'clips.jsonl',clip_records)
    write_lines(output/'pilot_review.jsonl',selected)
    write_json(output/'label_inventory.json',dict(inventory))
    write_json(output/'quality_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('annotation_sha256','timing_issues')},ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--pilot-per-style',type=int,default=15)
    args=parser.parse_args()
    if args.pilot_per_style < 1: parser.error('Pilot size must be positive')
    output = args.output or args.root/'processed/references-v1'
    if output.resolve() == args.root.resolve() or output.resolve().is_relative_to((args.root/'prepared').resolve()):
        parser.error('Output must not overwrite source data')
    process(args.root,output,args.pilot_per_style)

if __name__=='__main__': main()
