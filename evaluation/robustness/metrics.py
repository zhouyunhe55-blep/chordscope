"""Duration-weighted chord scores and one-to-one boundary matching."""
import numpy as np
import mir_eval
from training.robustness.native import HOP, SR


def frame_reference(intervals, count, duration):
    times = np.arange(count)*HOP/SR
    reference = np.full(count, 'X', dtype=object)
    for item in intervals:
        reference[(times >= item['start']) & (times < item['end'])] = item['label']
    weights = np.maximum(0., np.minimum(HOP/SR, duration-times))
    return reference.tolist(), weights


def chord_scores(reference, estimated, weights):
    if len(reference) != len(estimated) or len(weights) != len(reference):
        raise ValueError('Unaligned predictions/references')
    result = {}
    valid_reference = np.array([r != 'X' for r in reference])
    missing_prediction = np.array([e == 'X' for e in estimated])
    safe_estimated = ['N' if e == 'X' else e for e in estimated]
    for name in ('root', 'majmin', 'sevenths', 'tetrads', 'sevenths_inv'):
        scores = getattr(mir_eval.chord, name)(reference, safe_estimated)
        scores[missing_prediction & (scores >= 0)] = 0
        use = (scores >= 0) & valid_reference & (weights > 0)
        seconds = float(weights[use].sum())
        result[name] = dict(correct_seconds=float(np.sum(scores[use]*weights[use])),
                            evaluated_seconds=seconds,
                            accuracy=float(np.sum(scores[use]*weights[use])/seconds) if seconds else None)
    result['coverage'] = dict(total_seconds=float(weights.sum()),
        known_reference_seconds=float(weights[valid_reference].sum()),
        unknown_reference_seconds=float(weights[~valid_reference].sum()))
    return result


def boundaries(reference, predicted, intervals, tolerance=.1):
    # Score only transitions whose neighboring reference regions are known.
    known = [(r['start'], r['end']) for r in intervals if r['label'] != 'X']
    def eligible(t):
        eps = HOP/SR/2
        return all(any(a <= t+offset < b for a, b in known) for offset in (-eps, eps))
    ref = [intervals[i]['start'] for i in range(1, len(intervals))
           if intervals[i]['label'] != intervals[i-1]['label'] and eligible(intervals[i]['start'])]
    est = [i*HOP/SR for i in range(1, len(predicted))
           if predicted[i] != predicted[i-1] and eligible(i*HOP/SR)]
    matches = mir_eval.util.match_events(np.asarray(ref), np.asarray(est), tolerance) if ref and est else []
    errors = [abs(ref[i]-est[j]) for i, j in matches]
    return dict(reference_count=len(ref), predicted_count=len(est), matched_count=len(matches),
                matched_absolute_error_seconds=float(sum(errors)), tolerance_seconds=tolerance)


def aggregate(records):
    result = {}
    names = ['root', 'majmin', 'sevenths', 'tetrads', 'sevenths_inv']
    names += [name for name in ('full_structure', 'extended_structure')
              if all(name in r['scores'] for r in records)]
    for name in names:
        correct = sum(r['scores'][name]['correct_seconds'] for r in records)
        seconds = sum(r['scores'][name]['evaluated_seconds'] for r in records)
        result[name] = dict(accuracy=correct/seconds if seconds else None,
                            correct_seconds=correct, evaluated_seconds=seconds)
    for tolerance in ('0.1', '0.3'):
        totals = {key: sum(r['boundaries'][tolerance][key] for r in records)
                  for key in ('reference_count', 'predicted_count', 'matched_count', 'matched_absolute_error_seconds')}
        matched = totals['matched_count']
        precision = matched/totals['predicted_count'] if totals['predicted_count'] else 0.
        recall = matched/totals['reference_count'] if totals['reference_count'] else 0.
        totals.update(precision=precision, recall=recall,
            f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
            mean_matched_error_seconds=totals['matched_absolute_error_seconds']/matched if matched else None)
        result['boundary_'+tolerance] = totals
    result['records'] = len(records)
    result['groups'] = sorted({r['group_id'] for r in records})
    return result
