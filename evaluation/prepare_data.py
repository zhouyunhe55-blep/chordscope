"""CPU-only, selective extraction and provenance manifest. No inference or training."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile


def selected(archive, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe archive path: ' + name)
    if archive == 'JazzSAMBA-sync.zip':
        return name.startswith('sync/splits/') or ('/preferred/' in name and (name.endswith('/mixture.flac') or '/annotations/' in name))
    if archive == 'JazzSAMBA-catalog.zip':
        return True
    return bool(re.fullmatch(r'RWC_OpenAccess_WAV/RWC-G/RWC_G00[789]\.wav|RWC_OpenAccess_WAV/RWC-G/RWC_G01[012]\.wav', name)) or p.name.lower().startswith(('license', 'readme'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def extract(root, output, full=False):
    status = {x['file']: x for x in json.loads((root / 'status.json').read_text())['files']}
    jobs = []
    for archive in ('JazzSAMBA-catalog.zip', 'JazzSAMBA-sync.zip', 'RWC-CGJPR.zip'):
        item = status[archive]
        if item['state'] != 'verified' or (root / archive).stat().st_size != item['expected_bytes']:
            raise ValueError('Archive not verified: ' + archive)
        with zipfile.ZipFile(root / archive) as z:
            for info in z.infolist():
                if not info.is_dir() and (selected(archive, info.filename) or full):
                    selected(archive, info.filename)  # Validate every path even in full mode.
                    dest = output / info.filename
                    if dest.is_symlink() or any(p.is_symlink() for p in dest.parents):
                        raise ValueError('Symlink extraction destination')
                    jobs.append((archive, info.filename, info.file_size))
    needed = sum(size for _, name, size in jobs if not (output / name).exists() or (output / name).stat().st_size != size)
    if shutil.disk_usage(root).free < needed + 1024**3:
        raise ValueError('Insufficient disk space with 1 GiB reserve')
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / 'extraction.json'
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    hashes = {}
    for archive, name, size in jobs:
        dest = output / name
        if dest.exists() and dest.stat().st_size == size and previous.get(name) == digest(dest):
            hashes[name] = previous[name]
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + '.extracting')
        with zipfile.ZipFile(root / archive) as z, z.open(name) as source, temp.open('wb') as target:
            shutil.copyfileobj(source, target, 1024**2)
        # Reading the full ZIP member also verifies its CRC.
        if temp.stat().st_size != size:
            raise ValueError('Extracted size mismatch')
        temp.replace(dest)
        hashes[name] = digest(dest)
    receipt.write_text(json.dumps(hashes, indent=2))
    print(json.dumps({'selected_files': len(jobs), 'selected_bytes': sum(x[2] for x in jobs)}), flush=True)


def build(root, output):
    import soundfile as sf
    split = {}
    for partition in ('train', 'val', 'test'):
        for line in (output / 'sync/splits' / (partition + '.txt')).read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                if line.strip() in split:
                    raise ValueError('Overlapping official splits')
                split[line.strip()] = partition
    records = []
    for audio in sorted(output.glob('sync/songs/*/preferred/mixture.flac')):
        song = audio.parents[1].name
        sid = song.split('-', 1)[0]
        if sid not in split:
            raise ValueError('Missing official split: ' + sid)
        annotation = audio.parent / 'annotations/chords.csv'
        rows = list(csv.DictReader(annotation.open()))
        info = sf.info(str(audio))
        previous_end = 0.0
        intervals = []
        issues = []
        for row in rows:
            start, end = float(row['start_time']), float(row['end_time'])
            if not 0 <= start < end <= info.duration + 0.05 or start < previous_end - 1e-5:
                issues.append({'row': len(intervals) + 1, 'start': start, 'end': end, 'previous_end': previous_end, 'audio_duration': info.duration})
            intervals.append({'start': start, 'end': end, 'raw_label': row['chord'], 'source_fields': row})
            previous_end = end
        reference = annotation.with_suffix('.raw.json')
        reference.write_text(json.dumps(intervals, indent=2))
        records.append(dict(dataset='JazzSAMBA-sync', recording_id=song + '/preferred', work_id=song, style='jazz', style_source='dataset scope', split=split[sid], audio=str(audio.relative_to(root)), audio_sha256=digest(audio), duration=info.duration, sample_rate=info.samplerate, channels=info.channels, annotation=str(reference.relative_to(root)), reference_type='chart_aligned', review_status='timing_review_required' if issues else 'not_reviewed', timing_issues=issues, scored_seconds=0 if issues else sum(x['end']-x['start'] for x in intervals), license='See extracted LICENSE and Zenodo metadata; no redistribution assumed'))
    for audio in sorted(output.glob('RWC_OpenAccess_WAV/RWC-G/*.wav')):
        if audio.stem not in {'RWC_G%03d' % n for n in range(7, 13)}:
            continue
        info = sf.info(str(audio))
        records.append(dict(dataset='RWC-G', recording_id=audio.stem, work_id=audio.stem, style='rock', style_source='planned RWC-G G007-G012 candidates; verify catalog before formal evaluation', split='pilot_unassigned', audio=str(audio.relative_to(root)), audio_sha256=digest(audio), duration=info.duration, sample_rate=info.samplerate, channels=info.channels, annotation=None, reference_type='missing', review_status='needs_manual_annotation', scored_seconds=0, license='See RWC source terms and Zenodo metadata; no redistribution assumed'))
    if len(records) != 32:
        raise ValueError('Expected 26 jazz + 6 rock recordings, found ' + str(len(records)))
    target = root / 'manifests'
    target.mkdir(exist_ok=True)
    temp = target / 'recordings.jsonl.tmp'
    temp.write_text(''.join(json.dumps(row) + '\n' for row in records))
    temp.replace(target / 'recordings.jsonl')
    report = dict(recordings=len(records), jazz=sum(r['style']=='jazz' for r in records), rock=sum(r['style']=='rock' for r in records), total_audio_seconds=sum(r['duration'] for r in records), timing_review_recordings=[r['recording_id'] for r in records if r.get('timing_issues')], jazz_split_counts={s: sum(r['split']==s for r in records) for s in ('train','val','test')}, notes=['No model scores or training performed.', 'Raw reference symbols retained; chord-vocabulary conversion remains pending.', 'No audio outside annotation intervals is assumed to be no-chord.', 'RWC candidates require manual reference annotation and style confirmation.'])
    (target / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--full', action='store_true', help='Extract all archive members, including stems and non-pilot RWC audio')
    a = p.parse_args()
    root = a.root.resolve()
    output = root / 'prepared'
    extract(root, output, a.full)
    build(root, output)

if __name__ == '__main__':
    main()
