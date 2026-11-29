"""Balanced, procedural sampled-instrument chords with explicit ambiguous labels."""
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import librosa
import numpy as np
import soundfile as sf
from .native import ROOT,SR,HOP,vendor_context
from .next_data import save,sha
from .complex_catalog import OUT,FAMILIES,PITCHES,candidates,shared_targets,vocabulary

DATA=OUT/'data'
PROGRAMS={'train':[0,4,24,26,29,30,48,52],'val':[2,27,16],'test':[5,25,17,11]}
FONT=ROOT/'datasets/robustness/complex-soundfont/GeneralUser-GS.sf2'
SYNTH=None;SFID=None;CHORD=None


def initialize():
    global SYNTH,SFID,CHORD
    import tinysoundfont
    SYNTH=tinysoundfont.Synth(gain=-10,samplerate=SR);SFID=SYNTH.sfload(str(FONT))
    with vendor_context():
        from complex_chord import Chord
        CHORD=Chord


def render(events,program,duration):
    SYNTH.sounds_off(0);SYNTH.program_select(0,SFID,0,program)
    schedule=[]
    for e in events:
        for note in e['notes']:
            schedule.extend([(round(note['start']*SR),True,note),(round(note['end']*SR),False,note)])
    schedule.sort(key=lambda v:(v[0],v[1]));cursor=0;audio=[]
    for at,on,note in schedule:
        if at>cursor:audio.append(np.frombuffer(SYNTH.generate(at-cursor),np.float32).reshape(-1,2).mean(1).copy());cursor=at
        if on:SYNTH.noteon(0,note['pitch'],note['velocity'])
        else:SYNTH.noteoff(0,note['pitch'])
    if round(duration*SR)>cursor:audio.append(np.frombuffer(SYNTH.generate(round(duration*SR)-cursor),np.float32).reshape(-1,2).mean(1).copy())
    return np.concatenate(audio)


def arrangement(quality,index):
    family_id=list(FAMILIES).index(quality);rng=np.random.default_rng(2026112900+family_id*1000+index)
    root=index%12;split='train' if index<96 else 'val' if index<108 else 'test'
    events=[]
    for slot,(q,r) in enumerate([(quality,root),('maj' if index%2 else 'min',(root+int(rng.choice([2,5,7,9])))%12)]):
        base=48+r;intervals=FAMILIES[q];pitches=[base-12]
        for p in intervals:
            pitch=base+p
            if p<12 and rng.random()<.4:pitch+=12
            pitches.append(pitch)
        pitches=sorted(set(pitches));start=.25+slot*3.;end=2.75+slot*3.
        notes=[dict(pitch=int(p),start=start+float(rng.uniform(0,.065)),end=end-float(rng.uniform(0,.04)),
            velocity=int(rng.integers(65,111))) for p in pitches]
        options=candidates(pitches)
        intended=PITCHES[r]+':'+q+'/1'
        if intended not in options:raise ValueError('Intended template absent from compatible candidates')
        events.append(dict(start=max(n['start'] for n in notes)+.15,end=min(n['end'] for n in notes)-.15,
            intended=intended,candidates=options,notes=notes))
    fingerprint=hashlib.sha256(json.dumps(events,sort_keys=True).encode()).hexdigest()
    return dict(id=f'f{family_id:02d}-{index:03d}',family=quality,index=index,split=split,
        program=PROGRAMS[split][index%len(PROGRAMS[split])],events=events,duration=6.1,
        symbolic_fingerprint=fingerprint,seed=2026112900+family_id*1000+index)


def prepare(row):
    path=DATA/(row['id']+'.npz');metadata=path.with_suffix('.json')
    if path.exists() and metadata.exists():
        old=json.loads(metadata.read_text())
        if old['symbolic_fingerprint']!=row['symbolic_fingerprint'] or sha(path)!=old['cache_sha256']:raise ValueError('Synthetic cache changed')
        return old
    clean=render(row['events'],row['program'],row['duration'])
    from evaluation.robustness.mix_diagnostic import distortion,room
    changed=distortion(clean,6.) if row['index']%2 else room(clean,SR,row['seed'])
    waves=[clean,changed];features=[]
    for wave in waves:
        wave*=min(1.,.95/max(float(np.max(np.abs(wave))),1e-8))
        cqt=np.abs(librosa.hybrid_cqt(wave,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('F#0'),
            bins_per_octave=36,n_bins=288,tuning=None)).astype(np.float32)
        features.append(librosa.amplitude_to_db(cqt,ref=np.max).T[:,18:270].copy())
    count=len(features[0]);times=np.arange(count)*HOP/SR
    targets=np.full((count,6),-100,np.int64);pitch=np.zeros((count,12),np.float32);known=np.zeros(count,bool)
    regions=np.zeros(count,np.int64)
    for slot,event in enumerate(row['events']):
        use=(times>=event['start'])&(times<event['end']);known|=use;regions[use]=slot+1
        targets[use]=shared_targets(event['candidates'],CHORD)
        pcs=sorted({n['pitch']%12 for n in event['notes']});pitch[np.ix_(use,pcs)]=1
    np.savez_compressed(path,cqt=np.stack(features),targets=targets,pitch=pitch,known=known,regions=regions)
    result=dict(row,cache=path.name,cache_sha256=sha(path),ambiguous_events=sum(len(e['candidates'])>1 for e in row['events']),
        changed_view='simulated_overdrive' if row['index']%2 else 'simulated_room',
        reference_type='procedural intended harmony plus all exact compatible pitch-set aliases; not performed music ground truth')
    if row['index'] in (0,96,108):
        for name,wave in zip(['clean','changed'],waves):sf.write(DATA/(row['id']+'-'+name+'.wav'),wave,SR,subtype='PCM_16')
    save(metadata,result);return result


def main():
    DATA.mkdir(parents=True,exist_ok=True);vocabulary()
    provenance=json.loads((FONT.parent/'provenance.json').read_text())
    expected=next(r['sha256'] for r in provenance['files'] if r['name']==FONT.name)
    if sha(FONT)!=expected:raise ValueError('SoundFont changed')
    protocol=dict(families={k:v for k,v in FAMILIES.items()},instances_per_family=120,
        split_indices='0..95 train,96..107 val,108..119 test',programs=PROGRAMS,
        views=['sampled_instrument','simulated_overdrive_or_room'],source_soundfont=provenance,
        synthetic_generated_arrangements_not_independent_songs=True,
        ambiguity='all exact pitch-set aliases with measured MIDI bass; disagreeing chord heads ignored',
        no_omitted_chord_tones_in_this_first_controlled_batch=True,
        limitations=['single SoundFont bank','two-chord procedural grammar','not real performances or concert ground truth'],
        production_changed=False)
    pp=OUT/'data-protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Balanced-data protocol changed')
    save(pp,protocol)
    jobs=[arrangement(q,i) for q in FAMILIES for i in range(120)];rows=[]
    with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
        for row in pool.map(prepare,jobs,chunksize=4):
            rows.append(row)
            if len(rows)%120==0:print('Prepared balanced',len(rows),'/',len(jobs),row['family'],flush=True)
    if len({r['symbolic_fingerprint'] for r in rows})!=len(rows):raise ValueError('Repeated symbolic arrangement')
    save(DATA/'manifest.json',rows)
    save(OUT/'data-summary.json',dict(families=len(FAMILIES),generated_arrangements=len(rows),audio_views=len(rows)*2,
        split_counts={s:sum(r['split']==s for r in rows) for s in PROGRAMS},
        ambiguous_events=sum(r['ambiguous_events'] for r in rows),manifest_sha256=sha(DATA/'manifest.json'),
        weights_changed=False,not_independent_real_songs=True))


if __name__=='__main__':main()
