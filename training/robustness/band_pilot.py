"""Strict, explicitly provisional full-mixture MIDI labels for six compositions."""
from collections import Counter
import json
import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import yaml
from .native import ROOT,SR
from .next_data import save,sha

OUT=ROOT/'runs/robustness/band-pilot-v1'
PCS=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
INTERVALS=['1','b2','2','b3','3','4','b5','5','#5','6','b7','7']
TEMPLATES={'maj':{0,4,7},'min':{0,3,7},'dim':{0,3,6},'aug':{0,4,8},
    'sus2':{0,2,7},'sus4':{0,5,7},'7':{0,4,7,10},'maj7':{0,4,7,11},
    'min7':{0,3,7,10},'minmaj7':{0,3,7,11},'dim7':{0,3,6,9},'hdim7':{0,3,6,10},
    'maj6':{0,4,7,9},'min6':{0,3,7,9},'9':{0,2,4,7,10},'maj9':{0,2,4,7,11},'min9':{0,2,3,7,10}}


def classify(pitches):
    if not pitches:return 'N'
    pcs={p%12 for p in pitches}
    matches=[(root,name) for root in range(12) for name,pattern in TEMPLATES.items()
        if {(p-root)%12 for p in pcs}==pattern]
    # Do not silently choose Am7 over C6, or a root for symmetrical chords.
    if len(matches)!=1:return 'X'
    root,name=matches[0];bass=min(pitches)
    return PCS[root]+':'+name+'/'+INTERVALS[(bass-root)%12]


def pedal_end(instrument,note,duration):
    controls=sorted((c.time,c.value) for c in instrument.control_changes if c.number==64)
    state=0
    for time,value in controls:
        if time>note.end:break
        state=value
    if state<64:return min(duration,note.end)
    return min(duration,next((time for time,value in controls if time>note.end and value<64),duration))


def reference_from_midi(instruments,duration,step=.05):
    count=int(np.ceil(duration/step));times=np.arange(count)*step
    active=[set() for _ in times];bent=np.zeros(count,bool)
    for instrument in instruments:
        if instrument.is_drum:continue
        sounding=np.zeros(count,bool)
        for note in instrument.notes:
            end=pedal_end(instrument,note,duration)
            use=(times>=note.start)&(times<end);sounding|=use
            for i in np.flatnonzero(use):active[i].add(note.pitch)
        bends=sorted(instrument.pitch_bends,key=lambda b:b.time)
        for j,b in enumerate(bends):
            if b.pitch==0:continue
            end=bends[j+1].time if j+1<len(bends) else duration
            bent|=(times>=b.time)&(times<end)&sounding
    labels=['X' if bent[i] else classify(p) for i,p in enumerate(active)]
    runs=[];start=0
    for i in range(1,count+1):
        if i<count and labels[i]==labels[start]:continue
        left=start*step;right=min(duration,i*step);label=labels[start]
        if label not in ('X','N') and right-left>=.6:
            runs.extend([dict(start=left,end=left+.15,label='X'),
                dict(start=left+.15,end=right-.15,label=label),dict(start=right-.15,end=right,label='X')])
        else:runs.append(dict(start=left,end=right,label='X'))
        start=i
    merged=[]
    for r in runs:
        if merged and r['label']==merged[-1]['label']:merged[-1]['end']=r['end']
        else:merged.append(r)
    return merged


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'datasets/robustness/babyslakh/subset/babyslakh_16k'
    rows=[];uuids={};midi_hashes={}
    for index in range(1,7):
        name=f'Track{index:05d}';directory=source/name;meta=yaml.safe_load((directory/'metadata.yaml').read_text())
        split='train' if index<=3 else 'val' if index==4 else 'test'
        all_midi=directory/'all_src.mid';identity=sha(all_midi)
        for table,key in [(uuids,meta['UUID']),(midi_hashes,identity)]:
            if key in table and table[key]!=split:raise ValueError('Duplicate composition across splits')
            table[key]=split
        audio,sr=sf.read(directory/'mix.wav',dtype='float32',always_2d=True)
        duration=min(120.,len(audio)/sr);audio=audio[:round(duration*sr)];summed=np.zeros_like(audio)
        instruments=[];sources={};stems=[]
        for path in sorted((directory/'stems').glob('*.wav')):
            midi=directory/'MIDI'/(path.stem+'.mid')
            if not midi.exists():raise ValueError('Rendered stem lacks corresponding MIDI')
            part,part_sr=sf.read(path,dtype='float32',always_2d=True)
            if part_sr!=sr or len(part)<len(audio) or part.shape[1]!=audio.shape[1]:raise ValueError('Stem alignment/format mismatch')
            summed+=part[:len(audio)];m=pretty_midi.PrettyMIDI(str(midi))
            expected=meta['stems'][path.stem]['is_drum']
            if any(i.is_drum!=expected for i in m.instruments):raise ValueError('MIDI percussion identity mismatch')
            instruments.extend(m.instruments);sources[path.name]=sha(path);sources[midi.name]=sha(midi)
            stems.append(dict(id=path.stem,is_drum=expected,instrument=meta['stems'][path.stem]['inst_class']))
        gain=float(np.sum(audio.astype(np.float64)*summed)/max(np.sum(summed.astype(np.float64)**2),1e-12))
        residual=float(np.sqrt(np.mean((audio-gain*summed)**2))/max(np.sqrt(np.mean(audio**2)),1e-8))
        if residual>.02:raise ValueError('Mixture does not match rendered stem sum: '+name)
        reference=reference_from_midi(instruments,duration)
        from .prepare import validate_intervals
        validate_intervals(reference,duration)
        known=sum(r['end']-r['start'] for r in reference if r['label']!='X')
        counts=Counter(r['label'].split(':')[-1].split('/')[0] for r in reference if r['label']!='X')
        # Keep the audio on disk for listening QA, not as certified chord ground truth.
        sf.write(OUT/(name+'.wav'),audio,sr,subtype='FLOAT')
        result=dict(id=name,composition_uuid=meta['UUID'],split=split,duration=duration,
            reference=reference,eligible_seconds=known,coverage=known/duration,chord_events=sum(counts.values()),
            qualities=dict(counts),stems=stems,audio=name+'.wav',source_audio_sha256=sha(directory/'mix.wav'),
            source_midi_sha256=identity,source_files_sha256=sources,
            audio_sum_gain=gain,audio_sum_relative_residual=residual,
            label_status='provisional exact pitch-set MIDI derivation, NOT human-verified chord annotations')
        rows.append(result);print('Pilot',name,split,round(known,1),'eligible seconds',dict(counts),flush=True)
    save(OUT/'manifest.json',rows)
    save(OUT/'protocol.json',dict(source='https://zenodo.org/records/4603844',license='CC BY 4.0',
        selection='first six compositions, first120s; train1-3 val4 test5-6; prototype only',
        source_kind='sampled instrumental synthesis; not real live band, not real vocals',
        labels='union of active pitches across ALL rendered harmonic stems; exact unique template only',
        templates={k:sorted(v) for k,v in TEMPLATES.items()},step_seconds=.05,min_run_seconds=.6,edge_margin_seconds=.15,
        sustain_pedal='CC64 note ends extended to pedal release',pitch_bend='nonzero pitch-bend intervals excluded',
        unknowns='ambiguous roots, passing notes, unsupported pitch sets, short states, silence',
        reviewed_chord_events=0,training_started=False,not_ready_for_ground_truth_claims=True,
        target_100_compositions_reached=False,production_model_changed=False))


if __name__=='__main__':main()
