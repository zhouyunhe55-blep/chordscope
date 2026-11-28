"""Score the unchanged production fivefold engine on the same reference clips."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from training.chordformer import predict
from training.robustness.native import Native, HOP, SR
from .metrics import frame_reference, chord_scores, boundaries, aggregate


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    native = Native(0)
    rows = [json.loads(s) for s in a.manifest.read_text(encoding='utf-8').splitlines() if s]
    grouped, details = defaultdict(list), []
    for row in rows:
        if row['split'] != 'test':
            continue
        audio = (a.manifest.parent/row['audio']).resolve()
        if not audio.is_relative_to(a.manifest.parent.resolve()):
            raise ValueError('Audio escapes manifest root')
        result = predict(None, audio)
        count = int(np.floor(row['duration']*SR/HOP))+1
        reference, durations = frame_reference(row['reference'], count, row['duration'])
        estimated, _ = frame_reference(result['chords'], count, row['duration'])
        scores = chord_scores(reference, estimated, durations)
        valid = np.array([r != 'X' for r in reference]) & (durations > 0)
        exact = np.array([r != 'X' and np.array_equal(native.chord(r).to_numpy(), native.chord(e).to_numpy())
                          for r,e in zip(reference,estimated)])
        seconds, correct = float(durations[valid].sum()), float(durations[valid & exact].sum())
        scores['full_structure'] = dict(evaluated_seconds=seconds, correct_seconds=correct,
                                       accuracy=correct/seconds if seconds else None)
        record = dict(method='ChordFormer_fivefold', group_id=row['group_id'], recording_id=row['recording_id'],
            condition=row['condition'], scores=scores, elapsed_seconds=result['elapsed_seconds'],
            boundaries={str(t):boundaries(reference,estimated,row['reference'],t) for t in (.1,.3)})
        grouped[row['condition']].append(record);details.append(record)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(dict(summary={k:aggregate(v) for k,v in grouped.items()},
            details=details, promotion_allowed=False, limitations=['small reused acoustic-guitar development set']),indent=2),encoding='utf-8')
        print('Fivefold evaluated',row['recording_id'],row['condition'],flush=True)


if __name__ == '__main__':
    main()
