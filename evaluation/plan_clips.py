"""Create 30-second CPU review plans; never label unannotated audio as truth."""
import argparse
import json
import math
from pathlib import Path


def plan(records, seconds=30):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Clip length must be positive and finite')
    seen = set()
    for row in records:
        key = (row['dataset'], row['recording_id'])
        if key in seen:
            raise ValueError('Duplicate recording')
        seen.add(key)
        duration = row['duration']
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid audio duration')
        for index in range(math.ceil(duration / seconds)):
            start, end = index * seconds, min((index + 1) * seconds, duration)
            if end - start < 5:
                continue
            yield dict(dataset=row['dataset'], recording_id=row['recording_id'], work_id=row['work_id'], split=row['split'], style=row['style'], audio=row['audio'], audio_sha256=row['audio_sha256'], start=start, end=end, annotation=row['annotation'], review_status=row['review_status'], eligible_for_formal_evaluation=False, reference_type=row['reference_type'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=30)
    a = p.parse_args()
    records = [json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    clips = list(plan(records, a.seconds))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(c) + '\n' for c in clips))
    tmp.replace(a.output)
    print(json.dumps({'clips': len(clips), 'note': 'Plans only. No audio duplicated; no prediction or training performed.'}))

if __name__ == '__main__':
    main()
