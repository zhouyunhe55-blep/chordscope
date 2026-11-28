"""Create composition-disjoint GuitarSet paired-effects pilot manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from .augment import apply


def validate_intervals(intervals, duration):
    previous = 0.0
    for item in intervals:
        a, b = float(item['start']), float(item['end'])
        if not np.isfinite([a, b]).all() or abs(a-previous) > .002 or b <= a:
            raise ValueError('References must be finite, continuous and ordered')
        previous = b
    if not intervals or abs(previous-duration) > .002:
        raise ValueError('References must cover the recording')


def validate_splits(rows):
    groups, recordings, hashes = {}, {}, {}
    for row in rows:
        if row['split'] not in ('train', 'val', 'test'):
            raise ValueError('Unknown split')
        for table, key in ((groups, row['group_id']), (recordings, row['recording_id']),
                           (hashes, row['clean_sha256'])):
            if key in table and table[key] != row['split']:
                raise ValueError('Cross-split leakage: '+key)
            table[key] = row['split']


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--dataset', type=Path, default=Path('datasets/robustness/guitarset'))
    p.add_argument('--output', type=Path, default=Path('runs/robustness/pilot-data'))
    p.add_argument('--per-group', type=int, default=2)
    p.add_argument('--seconds', type=float, default=16)
    p.add_argument('--seed', type=int, default=20261128)
    a = p.parse_args()
    if a.per_group < 1 or not np.isfinite(a.seconds) or a.seconds < 4:
        p.error('Positive per-group and at least 4 seconds required')
    original = a.dataset/'original'
    jams = sorted(original.rglob('*_comp.jams'))
    if not jams:
        raise ValueError('Download official GuitarSet archives first')
    grouped = {}
    for path in jams:
        group = path.stem.split('_')[1].split('-')[0]
        grouped.setdefault(group, []).append(path)
    groups = sorted(grouped)
    if len(groups) != 15:
        raise ValueError('Unexpected GuitarSet composition groups: '+repr(groups))
    # Same composition across players, tempi and transpositions stays together.
    splits = {g: ('test' if g in ('Jazz2', 'Rock2') else
                  'val' if g in ('BN2', 'Funk2') else 'train') for g in groups}
    if set(splits.values()) != {'train', 'val', 'test'}:
        raise ValueError('Unexpected composition naming: '+repr(groups))
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, paths in sorted(grouped.items()):
        by_player = {}
        for path in paths:
            by_player.setdefault(path.stem.split('_')[0], []).append(path)
        selected = []
        while len(selected) < min(a.per_group, len(paths)):
            for player in sorted(by_player):
                if by_player[player] and len(selected) < a.per_group:
                    selected.append(by_player[player].pop(0))
        for path in selected:
            identifier = path.stem
            candidates = list(original.rglob(identifier+'_mix.wav'))
            if len(candidates) != 1:
                raise ValueError('Missing or ambiguous pickup audio for '+identifier)
            with candidates[0].open('rb') as source:
                clean_hash = hashlib.file_digest(source, 'sha256').hexdigest()
            audio, sr = sf.read(candidates[0], dtype='float32', always_2d=True,
                                frames=round(a.seconds*44100))
            duration = len(audio)/sr
            annotations = json.loads(path.read_text(encoding='utf-8'))['annotations']
            performed = [x for x in annotations if x['namespace'] == 'chord' and
                         'separate string' in x['annotation_metadata'].get('annotation_rules', '')]
            if len(performed) != 1:
                raise ValueError('Performed chord annotation not identified')
            intervals = []
            for d in performed[0]['data']:
                start, end = max(0., float(d['time'])), min(duration, float(d['time']+d['duration']))
                if end > start:
                    intervals.append(dict(start=start, end=end, label=d['value']))
            # GuitarSet chords can end before trailing audio; unknown is explicit.
            covered = []
            last = 0.
            for item in intervals:
                if item['start'] > last+.002:
                    covered.append(dict(start=last, end=item['start'], label='X'))
                elif item['start'] < last-.002:
                    raise ValueError('Overlapping references')
                item['start'] = last if abs(item['start']-last) <= .002 else item['start']
                covered.append(item)
                last = item['end']
            if last < duration:
                covered.append(dict(start=last, end=duration, label='X'))
            validate_intervals(covered, duration)
            seed = a.seed+int(hashlib.sha256(identifier.encode()).hexdigest()[:7], 16)
            for condition in ('clean', 'overdrive', 'room_noise', 'unseen_hardclip'):
                if condition == 'unseen_hardclip' and splits[group] != 'test':
                    continue
                result, effects = apply(audio, sr, condition, seed)
                name = identifier+'--'+condition+'.wav'
                sf.write(a.output/name, result, sr, subtype='FLOAT')
                rows.append(dict(recording_id=identifier, group_id=group, split=splits[group],
                    condition=condition, audio=name, reference=covered, duration=duration,
                    clean_sha256=clean_hash, seed=seed, effects=effects,
                    source='https://zenodo.org/records/3371780', license='CC BY 4.0',
                    reference_type='performed_chord_semiautomatic_not_fully_manual',
                    pretraining_overlap='unknown', style=group.rstrip('12')))
    validate_splits(rows)
    manifest = a.output/'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    (a.output/'split.json').write_text(json.dumps(dict(seed=a.seed, groups=splits,
        limitation='Small acoustic-guitar pilot; no real-live or human-reviewed distortion claims',
        performers_held_out=False), indent=2), encoding='utf-8')
    print(json.dumps(dict(manifest=str(manifest), records=len(rows), groups=splits)))


if __name__ == '__main__':
    main()
