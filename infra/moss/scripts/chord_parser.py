"""Parse native MOSS onset events without inventing chord labels."""
import json, math, re
ROOT=re.compile(r'^([A-G](?:#|b)?)(?::?(maj7|min7|m7|maj|min|m|7|sus2|sus4|dim|aug))?$')
EVENT=re.compile(r'^\[(\d+(?:\.\d+)?)\s*s\]\s+(.+?)\s*$')

def normalize_label(raw):
    if raw in {'N','X'}: return raw
    match=ROOT.fullmatch(raw)
    if not match: return None
    root,quality=match.groups()
    quality={'m':'min','m7':'min7'}.get(quality,quality or 'maj')
    return root+':'+quality

def validate_intervals(chords,duration):
    if not isinstance(chords,list) or not chords: raise ValueError('chords must be a nonempty list')
    previous=0.0
    for chord in chords:
        begin,end=chord['start'],chord['end']
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (begin,end)):
            raise ValueError('timestamps must be finite numbers')
        if not 0 <= begin < end <= duration+0.02: raise ValueError('invalid interval')
        if abs(begin-previous)>0.05: raise ValueError('gap or overlap')
        if not isinstance(chord.get('label'),str) or not chord['label'].strip(): raise ValueError('missing label')
        previous=end
    if abs(previous-duration)>0.05: raise ValueError('incomplete coverage')

def parse_native(text,duration):
    if not math.isfinite(duration) or duration<=0: raise ValueError('invalid duration')
    events=[]
    for line in text.strip().splitlines():
        if not line.strip(): continue
        match=EVENT.fullmatch(line.strip())
        if not match: raise ValueError('unrecognized native output line: '+line)
        onset=float(match.group(1)); raw=match.group(2).strip()
        if not 0<=onset<duration: raise ValueError('onset outside audio')
        if events and onset<=events[-1][0]: raise ValueError('onsets must be strictly increasing')
        events.append((onset,raw))
    if not events: raise ValueError('no chord events')
    warnings=['onset_only_output','ends_derived_from_next_onset_or_audio_end','accuracy_not_evaluated']
    chords=[]
    if events[0][0]>0:
        chords.append({'start':0.0,'end':events[0][0],'label':'X','raw_label':None,
                       'source':'uncovered_prefix','needs_review':True,'end_source':'first_model_onset'})
        warnings.append('leading_unknown_region')
    for i,(onset,raw) in enumerate(events):
        label=normalize_label(raw)
        if label is None: warnings.append('unsupported_label_preserved_as_raw')
        chords.append({'start':onset,'end':events[i+1][0] if i+1<len(events) else duration,
                       'label':label or 'X','raw_label':raw,'source':'moss',
                       'needs_review':True,'end_source':'next_model_onset' if i+1<len(events) else 'audio_duration'})
    validate_intervals(chords,duration)
    return chords,sorted(set(warnings))

def parse_json(text,duration):
    candidate=text.strip()
    if candidate.startswith('```'): candidate='\n'.join(candidate.splitlines()[1:-1])
    parsed=json.loads(candidate); chords=parsed['chords']
    validate_intervals(chords,duration)
    return chords,['accuracy_not_evaluated']
