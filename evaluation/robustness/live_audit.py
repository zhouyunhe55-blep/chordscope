"""Reproducible real audience-recording audit; proxy agreement is NOT accuracy.

Prepare references before running any candidate. Human chart vocabularies constrain
an independent chroma decoder; neither model outputs nor their agreement select
the scored frames. The resulting weak reference requires musician review.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import librosa
import mir_eval.chord
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'datasets/robustness/live'
OUTPUT = ROOT/'runs/robustness/live-audit'
ARCHIVE = 'gd1977-05-08.shure57.stevenson.29303.flac16'
CASES = [
    dict(id='mama-tried', title='Mama Tried', track='gd1977-05-08d01t10.mp3',
         chart='MamaTried', labels=['D:maj','G:maj','A:maj','B:min','C:maj','D:7'],
         key='D', note='GD chart includes C and Bm in chorus; A/A7 not resolved by triad proxy.'),
    dict(id='el-paso', title='El Paso', track='gd1977-05-08d01t04.mp3',
         chart='ElPaso', labels=['D:maj','G:maj','A:maj'], key='D',
         note='GD arrangement chart uses G; do not substitute Em from generic original-song charts.'),
    dict(id='not-fade-away', title='Not Fade Away', track='gd1977-05-08d03t02.mp3',
         chart='NotFadeAway', labels=['E:maj','A:maj','D:maj'], key='E',
         note='Track segues from St Stephen; score may not match segue or improvised vamp.'),
]
PARAMETERS = dict(source_offset_seconds=0., clip_seconds=120., sr=22050, hop=2205,
    n_fft=8192, transition_penalty=.8, emission_scale=8., margin=.08,
    boundary_exclusion_seconds=.3, minimum_run_seconds=.8, silence_db=-40.,
    reference_type='chart_vocabulary_constrained_chroma_proxy_NOT_human_ground_truth')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def intervals(labels, step, duration):
    result = []
    for i, label in enumerate(labels):
        start, end = i*step, min(duration, (i+1)*step)
        if start >= end:
            continue
        if result and result[-1]['label'] == str(label):
            result[-1]['end'] = end
        else:
            result.append(dict(start=start, end=end, label=str(label)))
    return result


def labels_at(items, times):
    result = np.full(len(times), 'X', dtype=object)
    for item in items:
        result[(times >= item['start']) & (times < item['end'])] = item['label']
    return result


def template(label):
    root, relative, _ = mir_eval.chord.encode(label)
    vector = np.roll(relative.astype(float), root)
    return vector / max(np.linalg.norm(vector), 1e-10)


def viterbi(similarity):
    frames, states = similarity.shape
    score = similarity[0]*PARAMETERS['emission_scale']
    back = np.zeros((frames, states), dtype=np.int32)
    penalty = PARAMETERS['transition_penalty']*(1-np.eye(states))
    for i in range(1, frames):
        choices = score[:, None]-penalty
        back[i] = choices.argmax(axis=0)
        score = choices.max(axis=0)+PARAMETERS['emission_scale']*similarity[i]
    state = int(score.argmax()); output = [state]
    for i in range(frames-1, 0, -1):
        state = int(back[i, state]); output.append(state)
    return np.array(output[::-1])


def prepare():
    manifest_path = OUTPUT/'manifest.json'
    if manifest_path.exists():
        raise ValueError('Frozen audit already exists. Use a NEW output directory for a new protocol.')
    rows = []
    for case in CASES:
        archive=case.get('archive',ARCHIVE)
        metadata_name=case.get('metadata_file','cornell-metadata.json')
        metadata=json.loads((SOURCE/metadata_name).read_text(encoding='utf-8'))
        path = SOURCE/case['track']
        expected = next(f['md5'] for f in metadata['files'] if f['name'] == path.name)
        if hashlib.md5(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Archive MD5 mismatch: '+path.name)
        with sf.SoundFile(path) as f:
            original_duration = len(f)/f.samplerate
            sr = f.samplerate
            x = f.read(round(PARAMETERS['clip_seconds']*sr), dtype='float32', always_2d=True)
        audio = OUTPUT/(case['id']+'.wav')
        sf.write(audio, x, sr, subtype='FLOAT')
        y = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=PARAMETERS['sr'])
        duration = len(y)/PARAMETERS['sr']; hop = PARAMETERS['hop']; step = hop/PARAMETERS['sr']
        # Independent diagnostic frontend, not the neural candidates' CQT.
        spectrum = np.abs(librosa.stft(y, n_fft=PARAMETERS['n_fft'], hop_length=hop))
        harmonic, _ = librosa.decompose.hpss(spectrum)
        chroma = librosa.feature.chroma_stft(S=harmonic**2, sr=PARAMETERS['sr'],
                                            n_fft=PARAMETERS['n_fft'], hop_length=hop)
        chroma = median_filter(chroma, size=(1,5))
        # Reduce broad-band floor; normalize without learning from candidates.
        chroma = np.maximum(0, chroma-np.percentile(chroma, 20, axis=0, keepdims=True))
        chroma /= np.maximum(np.linalg.norm(chroma, axis=0, keepdims=True), 1e-9)
        labels = case['labels']; similarity = chroma.T@np.stack([template(c) for c in labels]).T
        path_ids = viterbi(similarity)
        proxy = np.array(labels, dtype=object)[path_ids]
        times = np.arange(len(proxy))*step
        weights = np.clip(duration-times, 0., step)
        energies = np.array([np.sqrt(np.mean(y[int(t*PARAMETERS['sr']):
            min(len(y), int((t+step)*PARAMETERS['sr']))]**2)) if t < duration else 0. for t in times])
        # Duplicate pitch-class templates (D/D7 differs; root metrics remain separate).
        chosen = similarity[np.arange(len(proxy)), path_ids]
        alternative = similarity.copy(); alternative[np.arange(len(proxy)),path_ids] = -10
        margins = chosen-alternative.max(axis=1)
        mask = (margins >= PARAMETERS['margin']) & (energies >= energies.max()*10**(PARAMETERS['silence_db']/20)) & (weights > 0)
        raw_intervals = intervals(proxy, step, duration)
        for segment in raw_intervals:
            if segment['end']-segment['start'] < PARAMETERS['minimum_run_seconds']:
                mask[(times >= segment['start']) & (times < segment['end'])] = False
            for edge in (segment['start'],segment['end']):
                mask[np.abs(times-edge) <= PARAMETERS['boundary_exclusion_seconds']] = False
        # Acoustic transposition sanity check only, not a key ground-truth claim.
        shifts = [float((chroma.T@np.roll(np.stack([template(c) for c in labels]),shift,axis=1).T).max(axis=1).mean()) for shift in range(12)]
        reference = OUTPUT/(case['id']+'-proxy.json')
        reference_data = dict(type=PARAMETERS['reference_type'], reference=raw_intervals,
            scored_reference=intervals(np.where(mask,proxy,'X'),step,duration),
            eligible_seconds=float(weights[mask].sum()), excluded_seconds=float(weights[~mask].sum()),
            transposition_acoustic_similarity=shifts, strongest_acoustic_shift=int(np.argmax(shifts)),
            human_listening_verified=False, performance_error_free_verified=False,
            warning='Constrained vocab forces one chart chord even if performance differs; this is NOT independent ground truth.')
        save(reference, reference_data)
        np.savez_compressed(OUTPUT/(case['id']+'-evidence.npz'), chroma=chroma, times=times,
            margin=margins, eligible=mask, proxy=proxy.astype(str), weights=weights)
        row = dict(**case, source_url='https://archive.org/details/'+archive,
            download_url='https://archive.org/download/'+archive+'/'+path.name,
            chart_page='https://jdarks.com/grateful-dead',
            chart_url='https://img1.wsimg.com/blobby/go/d1ef9b66-7764-42bb-89ef-b2ce80022f37/downloads/'+case['chart']+'.pdf',
            source_md5=expected, source_sha256=digest(path), chart_sha256=digest(SOURCE/(case['chart']+'.pdf')),
            original_duration=original_duration, duration=duration, audio=audio.name,
            audio_sha256=digest(audio), proxy=reference.name, proxy_sha256=digest(reference),
            eligible_seconds=reference_data['eligible_seconds'])
        rows.append(row)
        print(case['id'],'frozen proxy seconds',round(row['eligible_seconds'],1),flush=True)
    save(manifest_path,dict(parameters=PARAMETERS, cases=rows, created_unix=time.time(),
        candidate_outputs_used=False, independent_concerts=len({r['source_url'] for r in rows}),
        independent_songs=len({r['title'] for r in rows}),
        performance_error_free_verified=False, human_timed_ground_truth=False))


def check_manifest():
    m=json.loads((OUTPUT/'manifest.json').read_text(encoding='utf-8'))
    for row in m['cases']:
        for field, checksum in [('audio','audio_sha256'),('proxy','proxy_sha256')]:
            if digest(OUTPUT/row[field]) != row[checksum]:
                raise ValueError('Frozen input changed: '+row[field])
    return m


def infer(method):
    m=check_manifest()
    if method == 'sheetsage2':
        from training.sheetsage2 import SheetSage2
        model=SheetSage2()
    if method == 'C0':
        import torch
        from training.robustness.native import Native, probabilities, HOP, SR
        native=Native(0)
    for row in m['cases']:
        audio=OUTPUT/row['audio']; start=time.monotonic()
        if method == 'chordformer':
            from training.chordformer import predict
            result=predict(None,audio)
        elif method == 'C2':
            from training.robustness.tone_predict import predict
            result=predict(audio,ROOT/'runs/robustness/tone-models/C2.pt')
        elif method == 'C0':
            hidden,duration=native.features(audio)
            with torch.no_grad():
                probs=probabilities(native.head,torch.as_tensor(hidden,device='cuda'))
            labels=native.decode([p.cpu().numpy() for p in probs])
            result=dict(engine='native_single_fold0',duration=duration,
                encoder_sha256=native.sha256,chords=intervals(labels,HOP/SR,duration))
        else:
            result=model.predict(audio)
        result['audit_manifest_sha256']=digest(OUTPUT/'manifest.json')
        result['audit_wall_seconds']=time.monotonic()-start
        save(OUTPUT/'predictions'/method/(row['id']+'.json'),result)
        print(method,row['id'],len(result['chords']),round(result['audit_wall_seconds'],1),flush=True)


def score():
    m=check_manifest(); records=[]; pairwise=[]; controls=[]
    for row in m['cases']:
        # Score only the hash-verified JSON, never an unverified visualization cache.
        proxy=json.loads((OUTPUT/row['proxy']).read_text(encoding='utf-8'))
        step=m['parameters']['hop']/m['parameters']['sr']
        times=np.arange(int(np.ceil(row['duration']/step))+1)*step
        weights=np.clip(row['duration']-times,0.,step)
        reference=labels_at(proxy['reference'],times).tolist()
        scored=labels_at(proxy['scored_reference'],times)
        mask=(scored!='X') & (weights>0); predictions={}
        tonic_values=mir_eval.chord.majmin(reference,[row['key']+':maj']*len(times))
        valid=mask & (tonic_values>=0)
        control_seconds=float(weights[valid].sum())
        controls.append(dict(song=row['id'], fixed_chord=row['key']+':maj',
            eligible_seconds=control_seconds,
            agreement=float(np.sum(weights[valid]*tonic_values[valid])/control_seconds)
                if control_seconds else None))
        for method in ('chordformer','C0','C2','sheetsage2'):
            p=json.loads((OUTPUT/'predictions'/method/(row['id']+'.json')).read_text(encoding='utf-8'))
            if p['audit_manifest_sha256'] != digest(OUTPUT/'manifest.json'):
                raise ValueError('Prediction uses another manifest')
            est=labels_at(p['chords'],times); predictions[method]=est
            def metric(name):
                safe=['N' if s == 'X' else s for s in est]
                values=getattr(mir_eval.chord,name)(reference,safe)
                values[est=='X']=0
                valid=mask & (values>=0)
                total=float(weights[valid].sum()); correct=float((weights[valid]*values[valid]).sum())
                return dict(agreement=correct/total if total else None,
                            matched_seconds=correct, eligible_seconds=total)
            roots={}
            for label,w in zip(est,weights):
                try:root=mir_eval.chord.split(label)[0] if label not in ('N','X') else label
                except Exception:root='X'
                roots[root]=roots.get(root,0.)+float(w)
            records.append(dict(song=row['id'],method=method,root=metric('root'),
                majmin=metric('majmin'),segments=len(p['chords']), root_duration=roots,
                wall_seconds=p['audit_wall_seconds']))
        for left,right in [('chordformer','sheetsage2'),('C0','C2')]:
            a,b=predictions[left],predictions[right]
            safe_a=['N' if c=='X' else c for c in a]; safe_b=['N' if c=='X' else c for c in b]
            values=mir_eval.chord.majmin(safe_a,safe_b)
            valid=(weights>0)&(values>=0); values[(a=='X')|(b=='X')]=0
            seconds=float(weights[valid].sum())
            pairwise.append(dict(song=row['id'],left=left,right=right,
                eligible_seconds=seconds,total_seconds=float(weights.sum()),
                agreement=float(np.sum(weights[valid]*values[valid])/seconds) if seconds else None))
    summary={}
    for method in ('chordformer','C0','C2','sheetsage2'):
        selected=[r for r in records if r['method']==method]
        summary[method]={}
        for name in ('root','majmin'):
            total=sum(r[name]['eligible_seconds'] for r in selected)
            correct=sum(r[name]['matched_seconds'] for r in selected)
            summary[method][name]=dict(agreement=correct/total if total else None,
                eligible_seconds=total,matched_seconds=correct)
    save(OUTPUT/'report.json',dict(metric_type='weak_reference_agreement_NOT_accuracy',
        manifest_sha256=digest(OUTPUT/'manifest.json'),summary=summary,records=records,pairwise=pairwise,
        fixed_tonic_controls=controls,
        promotion_allowed=False, human_review_complete=False,
        limitations=['one concert, three cover songs, first 120s each, not jazz or modern metal',
            'chart vocabulary constrains independent chroma proxy; proxy errors can affect all scores',
            'no musician has verified second-level labels or error-free performance',
            'no claim about complex chord accuracy, SATB, or source-separation fidelity',
            'C2 comparison to C0 is fairer than to fivefold ensemble; no retraining on these songs']))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=['prepare','chordformer','C0','C2','sheetsage2','score'])
    args=parser.parse_args()
    if args.stage=='prepare':
        OUTPUT.mkdir(parents=True,exist_ok=True);prepare()
    elif args.stage=='score':score()
    else:infer(args.stage)
