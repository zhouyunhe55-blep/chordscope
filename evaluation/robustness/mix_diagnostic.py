"""One-factor interference diagnostics, never a new blind test or model selection."""
from collections import defaultdict
import json
import librosa
import numpy as np
import soundfile as sf
from scipy import signal
import torch
from training.robustness.native import ROOT,Native,SR,HOP
from training.robustness.paired_data import DATA,MODELS
from training.robustness.paired_model import PairedChordModel
from training.robustness.next_data import save,sha,separator_model
from .paired_run import model_probabilities
from .next_run import decoder,score_record

OUT=ROOT/'runs/robustness/band-diagnostic-v1'
CONDITIONS=['clean','drive_mild','drive_strong','drums_minus6','drums_0',
            'room_only','noise_only','combined','clean_separated','combined_separated']


def rms(x):return max(float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2))),1e-8)


def distortion(x,drive):
    y=signal.resample_poly(x,4,1)
    y=np.tanh(y/rms(x)*.2*drive)
    return signal.resample_poly(y,1,4)[:len(x)]*rms(x)/rms(y)


def room(x,sr,seed):
    rng=np.random.default_rng(seed);t=np.arange(round(.6*sr))/sr
    ir=rng.standard_normal(len(t))*np.exp(-6.91*t/.6)
    ir*=.6/max(np.linalg.norm(ir),1e-8);ir[0]=1
    for delay,gain in [(.025,.35),(.047,.22),(.083,.14)]:ir[round(delay*sr)]+=gain
    y=signal.fftconvolve(x,ir)[:len(x)]
    return y*rms(x)/rms(y)


def perturb(x,drums,condition,sr=SR,seed=20261129):
    x=np.asarray(x,dtype=np.float32);d=np.asarray(drums,dtype=np.float32)
    if x.ndim!=1 or not len(x) or d.shape!=x.shape or not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError('Expected aligned finite mono waveforms')
    if condition not in CONDITIONS[:8]:raise ValueError('Unknown direct perturbation')
    y=x.copy()
    if condition in ('drive_mild','drive_strong','combined'):
        y=distortion(y,2. if condition=='drive_mild' else 8.)
    if condition in ('drums_minus6','drums_0','combined'):
        gain=10**(-6/20) if condition=='drums_minus6' else 1.
        y=y+d*(rms(x)/rms(d))*gain
    if condition in ('room_only','combined'):y=room(y,sr,seed)
    if condition in ('noise_only','combined'):
        noise=np.random.default_rng(seed).standard_normal(len(x))
        y=y+noise*rms(y)/(rms(noise)*10**(10/20))
    y=y.astype(np.float32)
    y*=min(1.,.98/max(float(np.max(np.abs(y))),1e-8))
    return y


def separated_other(x,separator):
    from demucs.apply import apply_model
    wave=librosa.resample(x,orig_sr=SR,target_sr=separator.samplerate)
    wave=torch.from_numpy(np.stack([wave,wave]));mean=wave.mean();std=wave.std()
    with torch.inference_mode():
        stems=apply_model(separator,((wave-mean)/std.clamp_min(1e-8))[None],device='cuda',
            split=True,segment=5,shifts=0,overlap=.25,progress=False)[0].cpu()*std
    other=stems[separator.sources.index('other')].mean(0).numpy()
    result=librosa.resample(other,orig_sr=separator.samplerate,target_sr=SR)
    if len(result)<len(x):raise ValueError('Separator output truncated')
    return result[:len(x)]


def main():
    OUT.mkdir(parents=True,exist_ok=True);cache=OUT/'audio';cache.mkdir(exist_ok=True)
    if (OUT/'report.json').exists():raise ValueError('Diagnostic already complete; preserve the frozen result')
    native=Native(0);dec=decoder();models={'C0':None}
    complete=json.loads((MODELS/'complete.json').read_text())
    for run in complete['runs']:
        if run['method']!='supervised_pair':continue
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Weights changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        if state['encoder_sha256']!=native.sha256:raise ValueError('Wrong backbone')
        m=PairedChordModel(native.net.chordfor).cuda().eval();m.load_state_dict(state['state'])
        models['S1_'+str(run['seed'])]=m
    rows=[r for r in json.loads((DATA/'manifest.json').read_text()) if r['split']=='test']
    drum_source=ROOT/'datasets/robustness/babyslakh/subset/babyslakh_16k/Track00001/stems/S01.wav'
    metadata=__import__('yaml').safe_load((drum_source.parents[1]/'metadata.yaml').read_text())
    if not metadata['stems']['S01']['is_drum']:raise ValueError('Distractor must be percussion only')
    drums,_=librosa.load(drum_source,sr=SR,mono=True);separator,sep_hash=separator_model()
    protocol=dict(conditions=CONDITIONS,models={k:sha(MODELS/(k.replace('S1_','')+'/supervised_pair.pt')) for k in models if k!='C0'},
        baseline_sha256=native.sha256,separator_sha256=sep_hash,drum_sha256=sha(drum_source),
        drum_source='BabySlakh Track00001 S01, sampled synthesized percussion, not a live drummer',
        files=[r['id'] for r in rows],seconds_per_file=60,source_view='directinput',
        synthetic_room_rt60_seconds=.6,noise_snr_db=10,drives=[2.,8.],drum_relative_rms_db=[-6,0],
        separation_output='Demucs other only; intentionally measures target loss, not an oracle guitar stem',
        selection='all five reused P2 Set1 files, first 60s; fixed before inference',
        labels='same v3 source-MIDI stable cores; X excluded',test_status='historical development diagnostics, NOT blind',
        production_model_changed=False)
    pp=OUT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Diagnostic protocol changed')
    save(pp,protocol);records=[]
    for row in rows:
        source=ROOT/f"datasets/robustness/guitar-techs/subset/P2_chords/audio/directinput/directinput_Set1_{row['quality']}.wav"
        if sha(source)!=row['source_hashes'][source.name]:raise ValueError('Original DI source changed')
        x,_=librosa.load(source,sr=SR,mono=True,duration=60);d=np.resize(drums,len(x))
        reference=[dict(start=r['start'],end=min(60.,r['end']),label=r['label']) for r in row['reference'] if r['start']<60]
        for condition in CONDITIONS:
            path=cache/(row['id']+'--'+condition+'.wav')
            # Regenerate on partial-run recovery; never trust an orphaned audio cache.
            if condition.endswith('_separated'):
                base='clean' if condition=='clean_separated' else 'combined'
                inp,_=sf.read(cache/(row['id']+'--'+base+'.wav'),dtype='float32')
                y=separated_other(inp,separator)
            else:y=perturb(x,d,condition)
            sf.write(path,y,SR,subtype='FLOAT')
            features,duration=native.cqt(path)
            if abs(duration-60)>.002:raise ValueError('Diagnostic duration changed')
            for method,model in models.items():
                prob,_=model_probabilities(native,model,torch.from_numpy(features))
                labels=dec.decode([np.maximum(p,1e-8) for p in prob],np.ones(len(features),dtype=int))
                record=score_record(native,dict(recording_id=row['id'],performance_id=row['id'],
                    group_id=row['quality'],condition=condition,reference=reference,duration=duration),labels)
                record.pop('boundaries');record.update(method=method,audio_sha256=sha(path),source_sha256=sha(source));records.append(record)
            print('Diagnosed',row['id'],condition,flush=True)
            save(OUT/'progress.json',dict(records=records))
    grouped=defaultdict(list)
    for r in records:grouped[r['method']+' / '+r['condition']].append(r)
    summary={}
    for key,items in grouped.items():
        summary[key]={}
        for metric,value in items[0]['scores'].items():
            if 'correct_seconds' not in value:continue
            correct=sum(r['scores'][metric]['correct_seconds'] for r in items);seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
            summary[key][metric]=dict(accuracy=correct/seconds if seconds else None,correct_seconds=correct,evaluated_seconds=seconds)
    save(OUT/'report.json',dict(summary=summary,records=records,protocol_sha256=sha(pp),
        limitations=['five repeated held-out exercise groups, first 60 seconds only','stable-core labels have selective coverage',
            'sampled percussion and simulated distortion/room/noise, not real concert accuracy','no bass, keys or actual vocals added',
            'all three S1 seeds reported, no best-seed selection']))


if __name__=='__main__':main()
