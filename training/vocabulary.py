"""Versioned, loss-aware Harte representation and explicit family projection."""
import re

VERSION = 'harte-pitchset-family-v1'
IGNORE = -100
QUALITIES = ['maj','min','7','maj7','min7','dim','dim7','hdim7','aug','sus2','sus4','5','maj6','min6','minmaj7']
TEMPLATES = {
 'maj':{0,4,7}, 'min':{0,3,7}, '7':{0,4,7,10}, 'maj7':{0,4,7,11},
 'min7':{0,3,7,10}, 'dim':{0,3,6}, 'dim7':{0,3,6,9}, 'hdim7':{0,3,6,10},
 'aug':{0,4,8}, 'sus2':{0,2,7}, 'sus4':{0,5,7}, '5':{0,7},
 'maj6':{0,4,7,9}, 'min6':{0,3,7,9}, 'minmaj7':{0,3,7,11}}


def harte_label(raw, notation='harte'):
    import mir_eval.chord as chord
    text=raw.strip()
    if text in ('N.C.','N.C','NC'): return 'N'
    if text in ('N','X'): return text
    if notation=='jazzsamba':
        m=re.fullmatch(r'([A-G][b#]?)(.*)',text)
        if not m: return text
        root,tail=m.groups()
        tail=tail.replace('-(M7)','minmaj7')
        if tail.startswith('-'):tail='min'+tail[1:]
        elif tail.startswith('M7'):tail='maj7'+tail[2:]
        elif tail.startswith('Maj'):tail='maj'+tail[3:]
        elif tail.startswith('o7'):tail='dim7'+tail[2:]
        elif tail=='o':tail='dim'
        if tail=='min7b5':tail='hdim7'
        if tail=='6/9':tail='maj6(9)'
        if tail=='6':tail='maj6'
        if tail=='min6':tail='min6'
        # Move inline alterations into Harte degree syntax; never interpret #5 alone as a triad.
        alt=re.fullmatch(r'(maj7|min7|7|9|11|13|maj6|min6)((?:[b#](?:5|9|11|13))+)(?:\(([^)]*)\))?',tail)
        if alt:
            degrees=re.findall(r'[b#](?:5|9|11|13)',alt[2])
            if alt[3]:degrees.extend(alt[3].split(','))
            # A changed fifth replaces the natural fifth.
            if any(x in degrees for x in ('b5','#5')):degrees.append('*5')
            tail=alt[1]+'('+','.join(degrees)+')'
        sus=re.fullmatch(r'(7|9|13)sus4',tail)
        if sus:
            degrees=['b7']+(['9'] if sus[1] in ('9','13') else [])+(['13'] if sus[1]=='13' else [])
            tail='sus4('+','.join(degrees)+')'
        if tail=='5':tail='(1,5)'
        text=root+':'+(tail or 'maj')
    elif notation!='harte':
        raise ValueError('Unknown source notation')
    text=re.sub(r'^([A-G][b#]*):6(?=$|[(/])',r'\1:maj6',text)
    # ChordScope pitch-name bass is accepted in addition to Harte bass degrees.
    if '/' in text:
        prefix,bass=text.rsplit('/',1)
        if re.fullmatch(r'[A-G][b#]*',bass):
            root=prefix.split(':')[0]
            delta=(chord.pitch_class_to_semitone(bass)-chord.pitch_class_to_semitone(root))%12
            degree=['1','b2','2','b3','3','4','b5','5','b6','6','b7','7'][delta]
            text=prefix+'/'+degree
    return text


def encode(raw, notation='harte'):
    import mir_eval.chord as chord
    result=dict(raw_label=raw, vocabulary_version=VERSION, root_target=IGNORE,quality_target=IGNORE,
                root_pc=None,bass_pc=None,relative_intervals=[],canonical_key='X',losses=[])
    if raw.strip()=='X':
        return dict(result,status='unknown',losses=['unknown_reference'])
    try:
        label=harte_label(raw,notation)
        if label=='N':return dict(result,status='no_chord',harte_label='N',root_target=12,canonical_key='N')
        root,bitmap,bass=chord.encode(label,reduce_extended_chords=True)
        intervals={i for i,x in enumerate(bitmap) if x>0}
        root=int(root)%12;bass_pc=(root+int(bass))%12
        _,shorthand,_,_=chord.split(label,reduce_extended_chords=True)
        quality={'':'','6':'maj6','minmaj7':'minmaj7'}.get(shorthand,shorthand)
        # Explicit interval-only power chords retain the absence of a third.
        matches=[q for q,s in TEMPLATES.items() if s==intervals]
        if matches:
            quality=matches[0]
        elif not shorthand:
            quality=''
        losses=[]
        quality_id=IGNORE
        if quality in TEMPLATES:
            expected=TEMPLATES[quality]
            missing=expected-intervals
            # Only an omitted perfect fifth may retain the declared family.
            if missing <= {7}:
                quality_id=QUALITIES.index(quality)
                if missing:losses.append('omitted_perfect_fifth')
                if intervals-expected:losses.append('extensions_or_alterations_projected')
            else:losses.append('family_masked_missing_defining_tones')
        else:losses.append('family_masked_unrepresented_pitchset')
        if bass_pc!=root:losses.append('inversion_preserved_not_trained')
        return dict(result,status='parsed',harte_label=label,root_target=root,quality_target=quality_id,
                    root_pc=root,bass_pc=bass_pc,relative_intervals=sorted(intervals),
                    canonical_key=f'{root}:'+','.join(map(str,sorted(intervals)))+f'/{bass_pc}',losses=losses)
    except (ValueError,chord.InvalidChordException) as exc:
        return dict(result,status='unsupported',losses=['parse_failed'],parse_error=str(exc)[:180])
