"""True synchronized DI/amp supervision from original Guitar-TECHS MIDI.

References are MIDI-derived, NOT manual concert harmony. Ambiguous/incomplete
pitch sets are X; we do not fill them with recognition-model predictions.
"""
from collections import Counter
import json
from pathlib import Path
import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy import signal
from .native import ROOT,Native,HOP,SR
from .next_data import save,sha
from .prepare import validate_intervals

OUT=ROOT/'runs/robustness/breakthrough-v1'
DATA=OUT/'paired-data-v3'
PROTOCOL=OUT/'paired-protocol-v3.json'
MODELS=OUT/'models-v3'
QUALITY={'maj':('maj',{0,4,7}),'min':('min',{0,3,7}),'7':('7',{0,4,7,10}),
         'Maj7':('maj7',{0,4,7,11}),'m7':('min7',{0,3,7,10})}
PITCHES=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
BASS=['1','b2','2','b3','3','4','b5','5','#5','6','b7','7']


def midi_reference(notes,quality,duration):
    suffix,pattern=QUALITY[quality];cells=[];discarded=Counter();events=[]
    valid_notes=sorted([n for n in notes if n.end-n.start>=.2 and n.velocity>=20],key=lambda n:n.start)
    for n in valid_notes:
        if not cells or float(n.start)-float(cells[-1][-1].start)>.75:cells.append([])
        cells[-1].append(n)
    known=[]
    for index,values in enumerate(cells):
        pcs={n.pitch%12 for n in values}
        roots=[r for r in range(12) if {(p-r)%12 for p in pcs}==pattern]
        if len(roots)!=1:
            discarded['incomplete_or_ambiguous_pitch_set']+=1;continue
        root=roots[0];bass=min(n.pitch for n in values)
        left=max(0.,max(float(n.start) for n in values)+.15)
        following=min(float(n.start) for n in cells[index+1]) if index+1<len(cells) else duration+.15
        right=min(duration,min(float(n.end) for n in values)-.15,following-.15)
        if right-left<.4:
            discarded['insufficient_stable_sustain']+=1;continue
        label=PITCHES[root]+':'+suffix+'/'+BASS[(bass-root)%12]
        known.append(dict(start=left,end=right,label=label,pitch_classes=sorted(pcs),
            bass_midi=bass,event_start=min(float(n.start) for n in values),cell=index,
            boundary_start=max(0.,min(float(n.start) for n in values)-.2),
            boundary_end=min(duration,following-.2 if index+1<len(cells) else max(float(n.end) for n in values)+.2)))
    intervals=[];cursor=0.
    for event in known:
        if event['start']<cursor:raise ValueError('Overlapping MIDI-derived cores')
        if event['start']>cursor:intervals.append(dict(start=cursor,end=event['start'],label='X'))
        intervals.append({k:event[k] for k in ('start','end','label')});cursor=event['end']
    if cursor<duration:intervals.append(dict(start=cursor,end=duration,label='X'))
    validate_intervals(intervals,duration)
    return intervals,known,dict(discarded)


def main():
    OUT.mkdir(parents=True,exist_ok=True);directory=DATA;directory.mkdir(exist_ok=True)
    source=ROOT/'datasets/robustness/guitar-techs'
    source_manifest=json.loads((source/'paired-manifest.json').read_text())
    protocol=dict(source='Guitar-TECHS official record 14963133',license='CC BY 4.0',
        selection='P1 Set1 train; P1 Set2 val; P2 Set1 test (different player/amp)',
        label_type='MIDI-derived stable chord cores, not musician-verified concert harmony',
        note_min_duration=.2,note_min_velocity=20,onset_cluster_max_gap_seconds=.75,
        sustain_margin_seconds=.15,min_core_seconds=.4,
        matched_pitch_set='exact quality-consistent set, one unique root; otherwise X',
        seeds=[20261129,20261130,20261131],epochs=8,steps_per_epoch=80,
        train_methods=['supervised_pair','pair_invariant'],
        views=['directinput','micamp','ego','exo'],
        early_trainable_layers=2,pitch_auxiliary_weight=.2,boundary_auxiliary_weight=.05,
        invariance_weight=.15,
        revision='v3: preserve invalid grid-based v1/v2; cluster actual MIDI onsets, no zero-origin assumption',
        max_tail_difference_seconds=3.,no_model_based_time_alignment=True,
        test_not_used_for_selection=True,source_manifest_sha256=sha(source/'paired-manifest.json'))
    save(PROTOCOL,protocol)
    native=Native(0);rows=[];quality_stats=[]
    for item in source_manifest:
        if not item['name'].endswith('.mid'):continue
        player=item['player'];stem=item['voicing']+'_'+item['quality'];identifier=player+'_'+stem
        midi=source/'subset'/item['name']
        paths=[source/'subset'/f'{player}_chords/audio/{view}/{view}_{stem}.wav' for view in ('directinput','micamp')]
        paths += [source/'subset'/f'{player}_chords/video/{view}/{view}_{stem}.mp3' for view in ('ego','exo')]
        waves=[librosa.load(p,sr=SR,mono=True)[0] for p in paths]
        lengths=[len(w)/SR for w in waves]
        if max(lengths)-min(lengths)>3.:raise ValueError('Paired audio tails require review')
        duration=min(lengths)
        m=pretty_midi.PrettyMIDI(str(midi));notes=[n for i in m.instruments if not i.is_drum for n in i.notes]
        reference,events,discarded=midi_reference(notes,item['quality'],duration)
        path=directory/(identifier+'.npz')
        if not path.exists():
            waves=[w[:round(duration*SR)] for w in waves]
            views=[]
            for wave in waves:
                cqt=np.abs(librosa.hybrid_cqt(wave,sr=SR,bins_per_octave=36,
                    fmin=librosa.note_to_hz('F#0'),n_bins=288,tuning=None,hop_length=HOP)).astype(np.float32)
                views.append(librosa.amplitude_to_db(cqt,ref=np.max).T[:,18:270])
            count=min(len(v) for v in views)
            targets=native.targets(reference,count);times=np.arange(count)*HOP/SR
            pitches=np.zeros((count,12),np.float32);known=np.zeros(count,bool);change=np.zeros(count,np.float32)
            boundary_known=np.zeros(count,bool)
            for event in events:
                use=(times>=event['start'])&(times<event['end']);known|=use
                pitches[np.ix_(use,event['pitch_classes'])]=1
                change[np.abs(times-event['event_start'])<=.08]=1
                boundary_known|=(times>=event['boundary_start'])&(times<event['boundary_end'])
            # Independent envelope lag diagnostic, never optimized using chord predictions.
            down=[librosa.resample(w,orig_sr=SR,target_sr=8000) for w in waves]
            envelopes=[np.sqrt(np.mean(w[:len(w)//80*80].reshape(-1,80)**2,1)) for w in down]
            delays=[0.]
            for b in envelopes[1:]:
                a=envelopes[0];limit=min(len(a),len(b));a=a[:limit]-a[:limit].mean();b=b[:limit]-b[:limit].mean()
                corr=signal.correlate(b,a,mode='full',method='fft');lags=signal.correlation_lags(limit,limit)
                use=np.abs(lags)<=50;delays.append(float(lags[use][np.argmax(corr[use])])*.01)
            if max(abs(v) for v in delays)>.1:raise ValueError('Audio-only alignment check requires review: '+identifier+str(delays))
            np.savez_compressed(path,cqt=np.stack([v[:count] for v in views]),targets=targets,
                pitch=pitches,known=known,boundary=change,boundary_known=boundary_known,envelope_lag_seconds=delays)
        with np.load(path) as z:lag=z['envelope_lag_seconds'].tolist()
        coverage=sum(e['end']-e['start'] for e in events)
        row=dict(id=identifier,split=item['split'],player=player,quality=item['quality'],voicing=item['voicing'],
            cache=path.name,duration=duration,reference=reference,events=events,
            covered_seconds=coverage,envelope_lag_seconds=lag,
            original_decoded_durations=lengths,tail_trim_seconds=[length-duration for length in lengths],
            source_hashes={p.name:sha(p) for p in paths+[midi]},cache_sha256=sha(path))
        rows.append(row);quality_stats.append(dict(id=identifier,split=item['split'],duration=duration,
            eligible_seconds=coverage,valid_chords=len(events),discarded=discarded,envelope_lag_seconds=lag,
            original_decoded_durations=lengths,tail_trim_seconds=[length-duration for length in lengths]))
        print('Paired prepared',identifier,len(events),'chords',round(coverage,1),'seconds',flush=True)
    save(directory/'manifest.json',rows);save(OUT/'paired-annotation-quality-v3.json',quality_stats)


if __name__=='__main__':main()
