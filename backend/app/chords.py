"""Loss-aware chord parsing. Unsupported labels remain visible."""
import re, math
ROOT = re.compile(r'^([A-G](?:#|b)?)(.*)$')
EVENT = re.compile(r'^\[(\d+(?:\.\d+)?)\s*s\]\s+(.+?)\s*$')

def normalize(raw):
    raw = raw.strip()
    if raw in ('X','N'): return raw
    if ':' in raw:
        try:
            import mir_eval.chord
            mir_eval.chord.encode(raw)
            return raw
        except (ValueError,KeyError,mir_eval.chord.InvalidChordException):pass
    m=ROOT.fullmatch(raw)
    if not m: return None
    root,tail=m.groups(); tail=tail.lstrip(':')
    bass=None
    if '/' in tail:
        tail,bass=tail.rsplit('/',1)
        if not re.fullmatch(r'[A-G](?:#|b)?',bass): return None
    aliases={'':'maj','m':'min','m7':'min7','m6':'min6','m9':'min9','m11':'min11','m13':'min13','m7b5':'hdim7','ø7':'hdim7','ø':'hdim7','o7':'dim7'}
    quality=aliases.get(tail,tail)
    if not re.fullmatch(r'(?:minmaj7|maj|min|dim|aug|hdim|sus2|sus4|add9|5|6|7|9|11|13)(?:6|7|9|11|13)?(?:(?:b|#)(?:5|9|11|13))*',quality): return None
    return root+':'+quality+('/'+bass if bass else '')

def validate(chords,duration):
    if not chords: raise ValueError('empty_chords')
    end=0
    for c in chords:
        a,b=c['start'],c['end']
        if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in (a,b)): raise ValueError('invalid_time')
        if not 0<=a<b<=duration+1e-6 or abs(a-end)>1e-5: raise ValueError('invalid_coverage')
        if not c.get('label'): raise ValueError('missing_label')
        end=b
    if abs(end-duration)>1e-5: raise ValueError('incomplete_coverage')

def parse(text,duration):
    if not math.isfinite(duration) or duration<=0: raise ValueError('invalid_duration')
    events=[]
    for line in text.strip().splitlines():
        if not line.strip(): continue
        m=EVENT.fullmatch(line.strip())
        if not m: raise ValueError('unrecognized_line: '+line[:100])
        onset=float(m[1]); raw=m[2].strip()
        if not 0<=onset<duration or (events and onset<=events[-1][0]): raise ValueError('invalid_onset')
        events.append((onset,raw))
    if not events: raise ValueError('no_events')
    chords=[]
    if events[0][0]>0: chords.append(dict(start=0,end=events[0][0],label='X',raw_label=None,parse_status='unknown',end_source='first_model_onset',needs_review=True))
    for i,(start,raw) in enumerate(events):
        label=normalize(raw)
        chords.append(dict(start=start,end=events[i+1][0] if i+1<len(events) else duration,label=label or 'X',raw_label=raw,parse_status='supported' if label else 'unsupported',end_source='next_model_onset' if i+1<len(events) else 'audio_duration',needs_review=True))
    validate(chords,duration)
    return chords
