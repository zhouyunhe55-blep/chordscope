"""Composition-disjoint mixture cache with pitch supervision and selective chords."""
from collections import Counter
import hashlib
import json
import time
import shutil
import librosa
import numpy as np
import pretty_midi
import yaml
from .native import ROOT,Native,SR,HOP
from .next_data import save,sha
from .band_pilot import pedal_end,reference_from_midi
from .prepare import validate_intervals

SOURCE=ROOT/'datasets/robustness/slakh100-v1'
OUT=ROOT/'runs/robustness/band100-v2'
SCHEMA='slakh100-native-cqt-rendered-midi-pitch-v1'


def fingerprint(midi):
    notes=[(n.start,n.end,n.pitch) for i in midi.instruments if not i.is_drum for n in i.notes]
    if not notes:raise ValueError('No harmonic notes in composition')
    origin=min(n[0] for n in notes);lowest=min(n[2] for n in notes)
    canonical=sorted((round(a-origin,3),round(b-origin,3),p-lowest) for a,b,p in notes)
    return hashlib.sha256(json.dumps(canonical,separators=(',',':')).encode()).hexdigest()


def pitch_targets(instruments,frames,duration):
    times=np.arange(frames)*HOP/SR;pitch=np.zeros((frames,12),bool)
    bass=np.full(frames,128,np.int16);bent=np.zeros(frames,bool);edge=np.zeros(frames,bool)
    for instrument in instruments:
        if instrument.is_drum:continue
        sounding=np.zeros(frames,bool)
        for note in instrument.notes:
            end=pedal_end(instrument,note,duration)
            use=(times>=note.start)&(times<end);sounding|=use
            pitch[use,note.pitch%12]=True;bass[use]=np.minimum(bass[use],note.pitch)
            edge|=(np.abs(times-note.start)<.03)|(np.abs(times-end)<.03)
        bends=sorted(instrument.pitch_bends,key=lambda b:b.time)
        for j,b in enumerate(bends):
            if b.pitch==0:continue
            end=bends[j+1].time if j+1<len(bends) else duration
            bent|=(times>=b.time)&(times<end)&sounding
    # Explicit silence targets are allowed; they are not no-chord labels.
    known=(times<duration)&~bent&~edge
    bass_class=np.where(bass<128,bass%12+1,0).astype(np.int64)
    return pitch.astype(np.float32),bass_class,known


def prepare(item,native):
    directory=SOURCE/item['directory'];identifier=directory.name
    for row in item['files']:
        if sha(directory/row['path'])!=row['sha256']:raise ValueError('Downloaded file changed')
    meta=yaml.safe_load((directory/'metadata.yaml').read_text())
    inventory=json.loads((directory/'remote-tree.json').read_text())
    stems={r['path'].rsplit('/',1)[-1].removesuffix('.flac') for r in inventory if '/stems/' in r['path'] and r['path'].endswith('.flac')}
    declared={name for name,s in meta['stems'].items() if s['audio_rendered']}
    if stems!=declared:raise ValueError('Rendered audio inventory disagrees with metadata: '+identifier)
    instruments=[]
    for name in sorted(stems):
        midi=directory/'MIDI'/(name+'.mid')
        if not midi.exists():raise ValueError('Rendered stem MIDI missing')
        part=pretty_midi.PrettyMIDI(str(midi));expected=meta['stems'][name]['is_drum']
        if any(i.is_drum!=expected for i in part.instruments):raise ValueError('MIDI instrument identity mismatch')
        instruments.extend(part.instruments)
    audio,sr=librosa.load(directory/'mix.flac',sr=SR,mono=True,duration=180)
    duration=len(audio)/sr
    identity=dict(schema=SCHEMA,source_files={r['path']:r['sha256'] for r in item['files']},
        max_seconds=180,step_seconds=HOP/SR,rendered_stems=sorted(stems))
    path=OUT/(item['split']+'--'+identifier+'.npz');row_path=path.with_suffix('.json')
    prior=ROOT/'runs/robustness/band100-v1'/path.name
    if not path.exists() and prior.exists() and prior.with_suffix('.json').exists():
        previous=json.loads(prior.with_suffix('.json').read_text())
        if previous['identity']==identity and sha(prior)==previous['cache_sha256']:
            shutil.copy2(prior,path);shutil.copy2(prior.with_suffix('.json'),row_path)
    if path.exists() and row_path.exists():
        result=json.loads(row_path.read_text())
        if result['identity']!=identity or sha(path)!=result['cache_sha256']:raise ValueError('Cache identity changed')
        return result
    cqt=np.abs(librosa.hybrid_cqt(audio,sr=SR,bins_per_octave=36,n_bins=288,
        fmin=librosa.note_to_hz('F#0'),hop_length=HOP,tuning=None)).astype(np.float32)
    features=librosa.amplitude_to_db(cqt,ref=np.max).T[:,18:270].copy();frames=len(features)
    reference=reference_from_midi(instruments,duration);validate_intervals(reference,duration)
    chord=native.targets(reference,frames)
    pitch,bass,pitch_known=pitch_targets(instruments,frames,duration)
    weights=np.maximum(0,np.minimum(HOP/SR,duration-np.arange(frames)*HOP/SR))
    chord_known=(chord[:,0]>=0)&(weights>0)
    np.savez_compressed(path,cqt=features,chord_targets=chord,pitch_targets=pitch,
        bass_targets=bass,pitch_known=pitch_known,chord_known=chord_known,frame_weights=weights.astype(np.float32))
    result=dict(id=identifier,split=item['split'],uuid=meta['UUID'],
        composition_fingerprint=fingerprint(pretty_midi.PrettyMIDI(str(directory/'all_src.mid'))),
        source_all_midi_sha256=sha(directory/'all_src.mid'),duration=duration,frames=frames,
        rendered_stems=len(stems),instrument_classes=sorted({meta['stems'][s]['inst_class'] for s in stems}),
        distorted_guitar_present=any(meta['stems'][s].get('program_num') in (29,30) for s in stems),
        source_original_duration_midi=pretty_midi.PrettyMIDI(str(directory/'all_src.mid')).get_end_time(),
        pitch_supervised_seconds=float(weights[pitch_known].sum()),
        strict_chord_supervised_seconds=float(weights[chord_known].sum()),
        strict_chord_reference_seconds=sum(r['end']-r['start'] for r in reference if r['label']!='X'),
        strict_chord_events=sum(r['label']!='X' for r in reference),reference=reference,
        cache=path.name,cache_sha256=sha(path),identity=identity,
        label_type='rendered-stem MIDI pitch targets plus selective unique-template chord candidates; NOT human-verified harmony')
    save(row_path,result);return result


def main():
    OUT.mkdir(parents=True,exist_ok=True);native=Native(0)
    selected=json.loads((SOURCE/'selection-v2.json').read_text());rows={};started=time.monotonic()
    protocol=dict(schema=SCHEMA,source_protocol_sha256=sha(SOURCE/'protocol-v2.json'),
        selection_sha256=sha(SOURCE/'selection-v2.json'),target_compositions=100,max_seconds_each=180,
        preserve_official_splits=True,source_kind='sampled synthesized instrumental mixtures; not live concerts or real vocals',
        pitch_supervision='union of active pitches of actually rendered harmonic stems; CC64 supported',
        pitch_unknown='active bent notes or within30ms of any harmonic MIDI on/off event',
        chord_supervision='strict unique complete pitch-set templates only, rest X; no prediction-filled labels',
        no_chord_note='pitch silence is auxiliary note absence, not certified N chord',
        exact_chord_labels_human_reviewed=0,training_started=False,production_model_changed=False)
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Data preparation protocol changed')
    save(pp,protocol)
    while len(rows)<len(selected):
        progressed=False
        for selected_row in selected:
            key=selected_row['path']
            if key in rows:continue
            directory=SOURCE/'subset'/key.removeprefix('data/Slakh2100_redux/')
            if not (directory/'download.json').exists():continue
            item=json.loads((directory/'download.json').read_text())
            result=prepare(item,native);rows[key]=result;progressed=True
            print('Prepared',len(rows),'/',len(selected),result['split'],result['id'],
                round(result['pitch_supervised_seconds'],1),'pitch seconds',
                round(result['strict_chord_supervised_seconds'],1),'chord seconds',flush=True)
            save(OUT/'progress.json',dict(completed=len(rows),total=len(selected),rows=list(rows.values())))
        if not progressed:
            if time.monotonic()-started>3600:raise RuntimeError('Awaiting remaining downloads; rerun safely after download completes')
            time.sleep(5)
    final=[rows[r['path']] for r in selected];groups={};fingerprints={};hashes={}
    old=ROOT/'datasets/robustness/babyslakh/subset/babyslakh_16k'
    if len(list(old.glob('*/metadata.yaml')))!=20 or len(list(old.glob('*/all_src.mid')))!=20:
        raise ValueError('Prior BabySlakh20 references required to certify no overlap')
    old_uuids={yaml.safe_load(p.read_text())['UUID'] for p in old.glob('*/metadata.yaml')}
    old_fingerprints={fingerprint(pretty_midi.PrettyMIDI(str(p))) for p in old.glob('*/all_src.mid')}
    for row in final:
        if row['uuid'] in old_uuids or row['composition_fingerprint'] in old_fingerprints:raise ValueError('Previously used BabySlakh composition found')
        for table,key in [(groups,row['uuid']),(fingerprints,row['composition_fingerprint']),(hashes,row['source_all_midi_sha256'])]:
            if key in table:raise ValueError('Duplicate composition detected: '+row['id'])
            table[key]=row['split']
    save(OUT/'manifest.json',final)
    summary=dict(compositions=len(final),unique_uuids=len(groups),unique_normalized_note_fingerprints=len(fingerprints),
        previous_babyslakh_overlap=0,counts=dict(Counter(r['split'] for r in final)),
        seconds=sum(r['duration'] for r in final),pitch_supervised_seconds=sum(r['pitch_supervised_seconds'] for r in final),
        strict_chord_supervised_seconds=sum(r['strict_chord_supervised_seconds'] for r in final),
        strict_chord_events=sum(r['strict_chord_events'] for r in final),
        compositions_with_distorted_guitar=sum(r['distorted_guitar_present'] for r in final),
        cache_bytes=sum((OUT/r['cache']).stat().st_size for r in final),
        per_split={s:dict(compositions=sum(r['split']==s for r in final),seconds=sum(r['duration'] for r in final if r['split']==s),
            pitch_seconds=sum(r['pitch_supervised_seconds'] for r in final if r['split']==s),
            chord_seconds=sum(r['strict_chord_supervised_seconds'] for r in final if r['split']==s)) for s in ['train','val','test']},
        human_verified_chord_events=0,training_started=False,production_model_changed=False,
        upstream_chordformer_pretraining_overlap='unknown',manifest_sha256=sha(OUT/'manifest.json'))
    save(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
