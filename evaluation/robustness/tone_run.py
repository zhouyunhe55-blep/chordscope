"""Evaluate C0/C1/C2/C3 on the same fixed development clips and frame grid."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from training.robustness.native import Native, SIZES
from training.robustness.tone import ToneModel, TONE_SCHEMA
from training.robustness.tone_train import load, forward
from .metrics import frame_reference, chord_scores, boundaries, aggregate


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows, data = load(a.manifest)
    native = Native(0)
    models = {'C0': ToneModel(native.net.chordfor.conformer_layers[-1], native.head, 'C0').cuda().eval()}
    fingerprint = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    for method in ('C1', 'C2', 'C3'):
        state = torch.load(a.models/(method+'.pt'), weights_only=True, map_location='cuda')
        if state['feature_schema'] != TONE_SCHEMA or state['manifest_sha256'] != fingerprint or state['encoder_sha256'] != native.sha256:
            raise ValueError('Mismatched tone checkpoint')
        model = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, method).cuda().eval()
        model.load_state_dict(state['state'], strict=True)
        models[method] = model
    grouped, details = defaultdict(list), []
    for row in rows:
        if row['split'] != 'test':
            continue
        item = data[row['recording_id'], row['condition']]
        reference, durations = frame_reference(row['reference'], len(item['prefix']), row['duration'])
        for method, model in models.items():
            with torch.no_grad():
                logits = forward(model, item)
                probs = [part.softmax(-1).cpu().numpy() for part in logits.split(SIZES, -1)]
            labels = native.decode(probs)
            scores = chord_scores(reference, labels, durations)
            known = np.array([r != 'X' for r in reference]) & (durations > 0)
            exact = np.array([r != 'X' and np.array_equal(native.chord(r).to_numpy(), native.chord(e).to_numpy())
                              for r,e in zip(reference,labels)])
            seconds = float(durations[known].sum()); correct = float(durations[known & exact].sum())
            scores['full_structure'] = dict(correct_seconds=correct, evaluated_seconds=seconds,
                                           accuracy=correct/seconds if seconds else None)
            record = dict(method=method, recording_id=row['recording_id'], group_id=row['group_id'],
                condition=row['condition'], scores=scores,
                boundaries={str(t): boundaries(reference, labels, row['reference'], t) for t in (.1, .3)})
            grouped[method+' / '+row['condition']].append(record);details.append(record)
        print('Tone evaluated',row['recording_id'],row['condition'],flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(summary={k:aggregate(v) for k,v in grouped.items()},
        details=details, encoder_sha256=native.sha256, manifest_sha256=fingerprint,
        promotion_allowed=False, limitations=['development clips reused, not a new blind test',
        'two held-out composition groups, acoustic guitar with synthetic effects',
        'tone proxy may encode register and content', 'single seed, short training run']),indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
