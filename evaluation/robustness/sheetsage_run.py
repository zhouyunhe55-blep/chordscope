"""Run pinned SheetSage2 on the identical fixed development-test audio files."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import numpy as np
import mir_eval.chord
from training.sheetsage2 import SheetSage2
from training.robustness.native import ROOT, HOP, SR
from training.robustness.prepare import validate_splits
from .metrics import frame_reference, chord_scores, boundaries, aggregate


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.manifest.read_text(encoding='utf-8').splitlines() if s]
    validate_splits(rows)
    spec = importlib.util.spec_from_file_location('s2_reference_structure', ROOT/'vendor/ChordFormer/complex_chord.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    def structure(label):
        if label == 'X':
            return None
        try:
            if ':' in label:
                root, rest = label.split(':', 1)
                root = ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'][mir_eval.chord.pitch_class_to_semitone(root)]
                label = root+':'+rest
            value = tuple(module.Chord(label).to_numpy().astype(int))
            if label != 'N' and -2 in value:
                return None
            return value
        except Exception:
            return None
    model = SheetSage2()
    grouped, details = defaultdict(list), []
    a.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = a.output.parent/'sheetsage2-predictions'
    predictions.mkdir(exist_ok=True)
    for row in rows:
        if row['split'] != 'test':
            continue
        audio = (a.manifest.parent/row['audio']).resolve()
        if not audio.is_relative_to(a.manifest.parent.resolve()):
            raise ValueError('Audio escapes manifest directory')
        result = model.predict(audio)
        name = row['recording_id']+'--'+row['condition']+'.json'
        (predictions/name).write_text(json.dumps(result, indent=2), encoding='utf-8')
        count = int(np.floor(row['duration']*SR/HOP))+1
        reference, durations = frame_reference(row['reference'], count, row['duration'])
        estimated, _ = frame_reference(result['chords'], count, row['duration'])
        scores = chord_scores(reference, estimated, durations)
        valid = np.array([r != 'X' for r in reference]) & (durations > 0)
        exact = np.array([r != 'X' and structure(r) is not None and structure(r) == structure(e)
                          for r,e in zip(reference,estimated)])
        seconds, correct = float(durations[valid].sum()), float(durations[valid & exact].sum())
        scores['full_structure'] = dict(evaluated_seconds=seconds, correct_seconds=correct,
                                       accuracy=correct/seconds if seconds else None)
        record = dict(method='SheetSage2_local_AR', group_id=row['group_id'], recording_id=row['recording_id'],
            condition=row['condition'], scores=scores, elapsed_seconds=result['elapsed_seconds'],
            missing_prediction_seconds=float(durations[np.array(estimated) == 'X'].sum()),
            boundaries={str(t): boundaries(reference, estimated, row['reference'], t) for t in (.1,.3)})
        grouped[row['condition']].append(record);details.append(record)
        a.output.write_text(json.dumps(dict(summary={k:aggregate(v) for k,v in grouped.items()},
            details=details, runtime=result['runtime'], inference=result['inference'],
            snapshots=result['snapshots'], promotion_allowed=False,
            limitations=['local compatibility environment and 30-second chord-focused prompt configuration',
                'not an official-paper reproduction', 'small reused development test, not real distortion or live proof']), indent=2),encoding='utf-8')
        print('SheetSage2 evaluated',row['recording_id'],row['condition'],flush=True)


if __name__ == '__main__':
    main()
