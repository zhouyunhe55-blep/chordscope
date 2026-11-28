"""Cache native prefixes and CQT without changing upstream model files."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .native import Native, HOP, SR
from .prepare import validate_splits, validate_intervals
from .tone import TONE_SCHEMA


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.manifest.read_text(encoding='utf-8').splitlines() if s]
    validate_splits(rows)
    native = Native(0)
    a.output.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        audio = (a.manifest.parent/row['audio']).resolve()
        if not audio.is_relative_to(a.manifest.parent.resolve()):
            raise ValueError('Audio escapes manifest root')
        with audio.open('rb') as f:
            audio_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        identity = dict(schema=TONE_SCHEMA, audio_sha256=audio_hash,
            encoder_sha256=native.sha256, reference=row['reference'])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        out = a.output/(key+'.npz')
        if not out.exists():
            x, duration = native.cqt(audio)
            if len(x) > 1200:
                raise ValueError('Use clips shorter than 27.8 seconds for tone training')
            validate_intervals(row['reference'], row['duration'])
            prefix = native.prefix(x)
            targets = native.targets(row['reference'], len(x))
            times = np.arange(len(x))*HOP/SR
            mask = np.ones(len(x), bool)
            for interval in row['reference']:
                mask &= np.abs(times-interval['start']) > .15
                mask &= np.abs(times-interval['end']) > .15
            temp = out.with_suffix('.tmp.npz')
            np.savez_compressed(temp, prefix=prefix, cqt=x, targets=targets,
                                mask=mask, identity=np.array(json.dumps(identity)))
            temp.replace(out)
        result = dict(row)
        result.update(cache=out.name, identity=key, encoder_sha256=native.sha256, feature_schema=TONE_SCHEMA)
        results.append(result)
        (a.output/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results), encoding='utf-8')
        print(len(results), '/', len(rows), row['recording_id'], row['condition'], flush=True)


if __name__ == '__main__':
    main()
