"""Explicit opt-in inference with an experimental head or component gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import soundfile as sf
import torch
from .models import ComponentGate
from .native import Native, ROOT, SIZES, HOP, SR, FEATURE_SCHEMA
from .train import make_head


def predict(audio, checkpoint_path):
    started = time.monotonic()
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cuda')
    if checkpoint.get('feature_schema') != FEATURE_SCHEMA:
        raise ValueError('Checkpoint uses an obsolete or unknown feature schema')
    native = Native(checkpoint['fold'])
    if native.sha256 != checkpoint['encoder_sha256']:
        raise ValueError('Experimental checkpoint and native encoder do not match')
    head = make_head(dict(state=checkpoint['head_state'])).eval()
    gate = None
    if checkpoint['method'] in ('F1', 'F2', 'Full'):
        gate = ComponentGate(shared=checkpoint['shared']).cuda().eval()
        gate.load_state_dict(checkpoint['state'], strict=True)
    os.environ.setdefault('TORCH_HOME', str(ROOT/'cache/torch'))
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio.functional as AF
    separator = get_model('htdemucs').eval()
    separator_rate = separator.samplerate
    x, sr = sf.read(audio, dtype='float32', always_2d=True)
    if not len(x) or x.shape[1] > 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty mono/stereo audio')
    duration = len(x)/sr
    wav = torch.from_numpy(x.T.copy())
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    if sr != separator.samplerate:
        wav = AF.resample(wav, sr, separator.samplerate)
    ref, scale = wav.mean(0), wav.mean(0).std()
    available = [True, False, False]
    fallback = None
    if scale > 1e-8:
        try:
            with torch.inference_mode():
                sources = apply_model(separator, ((wav-ref.mean())/scale)[None],
                    device='cuda', split=True, segment=5, shifts=0, overlap=.25,
                    progress=False)[0].cpu()*scale+ref.mean()
            instrumental = sum(sources[i] for i, name in enumerate(separator.sources) if name != 'vocals')
            bass = sources[separator.sources.index('bass')]
            signals = [wav, instrumental, bass]
            available[1:] = [float(s.square().mean()) > 1e-12 for s in signals[1:]]
        except (RuntimeError, ValueError) as exc:
            fallback = type(exc).__name__+': '+str(exc)
            signals = [wav, wav, wav]
            torch.cuda.empty_cache()
    else:
        signals = [wav, wav, wav]
    del separator
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as temp:
        features = []
        for i, signal in enumerate(signals):
            if not available[i] and features:
                features.append(features[0].copy())
                continue
            p = Path(temp)/f'{i}.wav'
            sf.write(p, signal.T.numpy(), separator_rate, subtype='FLOAT')
            hidden, _ = native.features(p)
            features.append(hidden)
    if len({len(h) for h in features}) != 1:
        raise ValueError('Input views are not aligned')
    hidden = torch.as_tensor(np.stack(features, axis=1), device='cuda')
    with torch.no_grad():
        logits = head(hidden)
        if gate:
            probs, weights = gate(logits, torch.as_tensor(np.tile(available, (len(hidden), 1)), device='cuda'))
            mean_weights = weights.mean(0).cpu().tolist()
        else:
            probs = [part[:, 0].softmax(-1) for part in logits.split(SIZES, -1)]
            mean_weights = [[1., 0., 0.]]*6
    labels = native.decode([p.cpu().numpy() for p in probs])
    chords = []
    for i, label in enumerate(labels):
        start = i*HOP/SR
        end = min(duration, (i+1)*HOP/SR)
        if end <= start:
            continue
        if chords and chords[-1]['label'] == label:
            chords[-1]['end'] = end
        else:
            chords.append(dict(start=start, end=end, label=label, raw_label=label,
                               parse_status='supported', needs_review=True))
    if not chords:
        raise RuntimeError('No decoded chords')
    chords[0]['start'], chords[-1]['end'] = 0., duration
    with Path(checkpoint_path).open('rb') as f:
        checkpoint_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(schema_version='1.0', engine='chordformer_robust_experimental',
        method=checkpoint['method'], quality_status='experimental_needs_review',
        duration=duration, chords=chords, encoder_sha256=native.sha256,
        checkpoint_sha256=checkpoint_hash, feature_schema=FEATURE_SCHEMA,
        views=['mix', 'instrumental', 'bass'], available=available,
        mean_component_weights=mean_weights, separation_fallback=fallback,
        elapsed_seconds=round(time.monotonic()-started, 3),
        warnings=['not_validated_on_real_live_or_distorted_electric_guitar',
                  'single_fold_not_fivefold', 'predictions_uncalibrated',
                  'guitarset_pretraining_overlap_unknown'])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = predict(a.audio, a.checkpoint)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(a.output), chords=len(result['chords']),
                         elapsed_seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
