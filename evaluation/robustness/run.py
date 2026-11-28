"""Evaluate frozen native baseline, paired training and gates on held-out songs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from training.robustness.models import ComponentGate
from training.robustness.native import Native, SIZES
from training.robustness.train import load_rows, make_head
from .metrics import frame_reference, chord_scores, boundaries, aggregate


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=('val', 'test'), default='test')
    a = p.parse_args()
    torch.set_num_threads(4)
    rows, data = load_rows(a.manifest)
    base = torch.load(a.manifest.parent/'native-head.pt', weights_only=True, map_location='cuda')
    native = Native(base['fold'])
    if native.sha256 != base['encoder_sha256']:
        raise ValueError('Native checkpoint mismatch')
    baseline = make_head(base).eval()
    models = {}
    fingerprint = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    for method in ('T1', 'T2', 'F1', 'F2', 'Full'):
        path = a.models/(method+'.pt')
        if not path.exists():
            raise ValueError('Missing ablation checkpoint '+str(path))
        checkpoint = torch.load(path, weights_only=True, map_location='cuda')
        if checkpoint['encoder_sha256'] != native.sha256 or checkpoint['manifest_sha256'] != fingerprint:
            raise ValueError('Incompatible checkpoint '+method)
        head = make_head(dict(state=checkpoint['head_state'])).eval()
        gate = None
        if method in ('F1', 'F2', 'Full'):
            gate = ComponentGate(shared=checkpoint['shared']).cuda().eval()
            gate.load_state_dict(checkpoint['state'], strict=True)
        models[method] = head, gate
    details, grouped = [], defaultdict(list)
    started = time.monotonic()
    structures = {}
    def structure(label):
        if label not in structures:
            structures[label] = tuple(native.chord(label).to_numpy().astype(int).tolist())
        return structures[label]
    for row in rows:
        if row['split'] != a.split:
            continue
        sample = data[(row['recording_id'], row['condition'])]
        x = torch.as_tensor(sample['hidden'].transpose(1, 0, 2), device='cuda')
        available = torch.as_tensor(np.tile(sample['available'], (len(x), 1)), device='cuda')
        with torch.no_grad():
            logits = baseline(x)
            native_probs = [part.softmax(-1) for part in logits.split(SIZES, -1)]
            predictions = {'B0_single': [q[:, 0] for q in native_probs],
                           'B1_instrumental': [q[:, 1] if sample['available'][1] else q[:, 0] for q in native_probs]}
            for name, limit in (('B2_mean2', 2), ('B2_mean3', 3)):
                mask = available[:, :limit]
                predictions[name] = [(q[:, :limit]*mask[..., None]).sum(1)/mask.sum(1, keepdim=True)
                                     for q in native_probs]
            for method, (head, gate) in models.items():
                output = head(x)
                if gate:
                    probs, weights = gate(output, available)
                    predictions[method] = probs
                else:
                    predictions[method] = [part[:, 0].softmax(-1) for part in output.split(SIZES, -1)]
        reference, durations = frame_reference(row['reference'], len(x), row['duration'])
        for method, tensors in predictions.items():
            probabilities = [q.cpu().numpy() for q in tensors]
            labels = native.decode(probabilities)
            scores = chord_scores(reference, labels, durations)
            known = np.array([label != 'X' for label in reference]) & (durations > 0)
            exact = np.array([r != 'X' and structure(r) == structure(e) for r, e in zip(reference, labels)])
            extended = np.array([r != 'X' and any(v > 0 for v in structure(r)[2:]) for r in reference]) & known
            for metric, mask in (('full_structure', known), ('extended_structure', extended)):
                seconds = float(durations[mask].sum())
                correct = float(durations[mask & exact].sum())
                scores[metric] = dict(correct_seconds=correct, evaluated_seconds=seconds,
                                      accuracy=correct/seconds if seconds else None)
            component = {}
            for k, q in enumerate(probabilities):
                target = sample['targets'][:, k]
                use = (target >= 0) & (durations > 0)
                component[str(k)] = dict(evaluated_seconds=float(durations[use].sum()),
                    correct_seconds=float(durations[use & (q.argmax(-1) == target)].sum()))
            record = dict(method=method, group_id=row['group_id'], recording_id=row['recording_id'],
                condition=row['condition'], scores=scores, component_before_hmm=component,
                boundaries={str(t): boundaries(reference, labels, row['reference'], t) for t in (.1, .3)})
            details.append(record); grouped[(method, row['condition'])].append(record)
        print('Evaluated', row['recording_id'], row['condition'], flush=True)
    report = dict(schema=1, split=a.split, encoder_sha256=native.sha256,
        manifest_sha256=fingerprint, elapsed_seconds=time.monotonic()-started,
        summary={method+' / '+condition: aggregate(records) for (method, condition), records in grouped.items()},
        details=details, promotion_allowed=False,
        limitations=['single native encoder fold, not fivefold product baseline',
            'GuitarSet acoustic guitar with synthetic effects; not real electric-guitar or live validation',
            'performed labels are semi-automatic; no independent manual review in this pilot',
            'possible pretraining overlap unknown; composition grouping only prevents new split leakage',
            'very small held-out sample; not evidence of general accuracy improvement',
            'probabilities uncalibrated; no correctness-probability claim'])
    # Group bootstrap resamples whole compositions, never individual effect frames.
    comparisons = []
    conditions = sorted({r['condition'] for r in details})
    for condition in conditions:
        baseline_records = [r for r in details if r['method'] == 'B0_single' and r['condition'] == condition]
        groups = sorted({r['group_id'] for r in baseline_records})
        for method in ('T1', 'T2', 'F1', 'F2', 'Full'):
            values = []
            for group in groups:
                b = aggregate([r for r in baseline_records if r['group_id'] == group])['root']
                m = aggregate([r for r in details if r['method'] == method and
                               r['condition'] == condition and r['group_id'] == group])['root']
                values.append([b['correct_seconds'], b['evaluated_seconds'],
                               m['correct_seconds'], m['evaluated_seconds']])
            if not values:
                continue
            values = np.asarray(values)
            rng = np.random.default_rng(20261128)
            summed = values[rng.integers(0, len(groups), (500, len(groups)))].sum(1)
            differences = summed[:, 2]/summed[:, 3]-summed[:, 0]/summed[:, 1]
            comparisons.append(dict(method=method, condition=condition, independent_groups=len(groups),
                root_delta_interval=np.quantile(differences, [.025, .975]).tolist(),
                interpretation='descriptive pilot only; insufficient independent groups for general claims'))
    report['grouped_bootstrap'] = comparisons
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Report:', a.output, flush=True)


if __name__ == '__main__':
    main()
