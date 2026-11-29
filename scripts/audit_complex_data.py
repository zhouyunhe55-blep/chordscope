"""Check all controlled labels and note-only split identities, without model scores."""
from collections import Counter
import hashlib
import json
import mir_eval.chord
import numpy as np
from training.robustness.complex_catalog import OUT
from training.robustness.complex_data import DATA,PROGRAMS
from training.robustness.native import vendor_context
from training.robustness.next_data import save,sha


def main():
    rows=json.loads((DATA/'manifest.json').read_text());seen={};counts=Counter()
    with vendor_context():from complex_chord import Chord
    for row in rows:
        notes=[n for e in row['events'] for n in e['notes']]
        origin=min(n['start'] for n in notes);lowest=min(n['pitch'] for n in notes)
        key=hashlib.sha256(json.dumps(sorted((round(n['start']-origin,4),round(n['end']-origin,4),n['pitch']-lowest) for n in notes)).encode()).hexdigest()
        if key in seen:raise ValueError('Repeated/transposed note arrangement: '+row['id'])
        seen[key]=row['split']
        if row['program'] not in PROGRAMS[row['split']]:raise ValueError('Held-out sound program mismatch')
        if sha(DATA/row['cache'])!=row['cache_sha256']:raise ValueError('Balanced cache changed')
        for event in row['events']:
            actual={n['pitch']%12 for n in event['notes']};bass=min(n['pitch'] for n in event['notes'])%12
            for label in event['candidates']:
                # This audit compares pitch CLASSES: fold 9/11/13 into the octave.
                root,pitches,b=mir_eval.chord.encode(label,reduce_extended_chords=True)
                encoded={(root+i)%12 for i in np.flatnonzero(pitches)}
                if encoded!=actual or (root+b)%12!=bass:raise ValueError('Candidate does not match generated pitch set/bass')
            counts['events']+=1;counts['ambiguous_events']+=len(event['candidates'])>1
        with np.load(DATA/row['cache']) as z:
            if z['cqt'].shape[0]!=2 or not np.isfinite(z['cqt']).all():raise ValueError('Bad features')
            if not ((z['regions']>0)==z['known']).all():raise ValueError('Bad stable regions')
            if not (z['targets'][~z['known']]==-100).all():raise ValueError('Targets outside stable core')
        counts['arrangements']+=1
    save(OUT/'data-audit.json',dict(counts,unique_note_only_normalized_fingerprints=len(seen),
        repeated_or_transposed_note_sequences=0,candidate_pitch_sets_and_basses_match=True,
        held_out_programs_disjoint=True,all_cache_sha256_verified=True,
        not_independent_real_songs=True,manual_concert_gold_created=False))
    print(dict(counts),flush=True)


if __name__=='__main__':main()
