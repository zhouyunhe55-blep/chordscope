"""Duration-weighted exact-symbol agreement on reviewed reference intervals.
This is not a mir_eval triads/sevenths metric; no enharmonic or quality mapping.
"""
import argparse
import json
import math
from pathlib import Path


def validate(events, duration):
    previous = 0.0
    for event in events:
        start, end = event['start'], event['end']
        if any(isinstance(t, bool) or not isinstance(t, (float, int)) or not math.isfinite(t) for t in (start, end)):
            raise ValueError('Non-finite interval')
        if not 0 <= start < end <= duration or start < previous:
            raise ValueError('Invalid or overlapping interval')
        if not isinstance(event.get('label'), str) or not event['label']:
            raise ValueError('Missing label')
        previous = end


def score(reference, prediction, duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid duration')
    validate(reference, duration)
    validate(prediction, duration)
    supported = [x for x in reference if x['label'] != 'X']
    reference_seconds = sum(x['end'] - x['start'] for x in reference)
    denominator = sum(x['end'] - x['start'] for x in supported)
    matched = covered = 0.0
    j = 0
    for ref in supported:
        while j < len(prediction) and prediction[j]['end'] <= ref['start']:
            j += 1
        k = j
        while k < len(prediction) and prediction[k]['start'] < ref['end']:
            pred = prediction[k]
            overlap = max(0.0, min(ref['end'], pred['end']) - max(ref['start'], pred['start']))
            covered += overlap
            if pred['label'] == ref['label'] and pred['label'] != 'X':
                matched += overlap
            k += 1
    return dict(metric='exact_symbol_duration_agreement_v1', duration=duration, reference_seconds=reference_seconds, scored_seconds=denominator, excluded_unknown_reference_seconds=reference_seconds-denominator, unannotated_seconds=duration-reference_seconds, prediction_covered_seconds=covered, correct_seconds=matched, score=matched/denominator if denominator else None, coverage=covered/denominator if denominator else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--prediction', type=Path, required=True)
    p.add_argument('--duration', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    ref = json.loads(a.reference.read_text())
    if ref.get('review_status') != 'reviewed' or ref.get('label_space') != 'chordscope-canonical-v1':
        raise ValueError('A reviewed reference in the declared canonical label space is required')
    pred = json.loads(a.prediction.read_text())
    if pred.get('label_space') != ref['label_space']:
        raise ValueError('Label spaces differ')
    report = score(ref['chords'], pred['chords'], a.duration)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
