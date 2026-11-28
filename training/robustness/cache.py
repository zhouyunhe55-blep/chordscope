"""Freeze native encoders and cache aligned mix/accompaniment/bass evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
import torch
from .native import Native, HOP, SR, ROOT, CQT_CROP_START, FEATURE_SCHEMA
from .prepare import validate_intervals, validate_splits

VIEWS = ('mix', 'instrumental', 'bass')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fold', type=int, default=0)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.manifest.read_text(encoding='utf-8').splitlines() if line]
    validate_splits(rows)
    a.output.mkdir(parents=True, exist_ok=True)
    native = Native(a.fold)
    os.environ.setdefault('TORCH_HOME', str(ROOT/'cache/torch'))
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio.functional as AF
    separator = get_model('htdemucs').eval()
    for param in separator.parameters():
        param.requires_grad_(False)
    weights = ROOT/'cache/torch/hub/checkpoints/955717e8-8726e21a.th'
    with weights.open('rb') as f:
        separation_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    results = []
    for row in rows:
        path = (a.manifest.parent/row['audio']).resolve()
        if not path.is_relative_to(a.manifest.parent.resolve()):
            raise ValueError('Audio escapes manifest root')
        with path.open('rb') as f:
            audio_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        identity = dict(schema=2, feature_schema=FEATURE_SCHEMA, encoder_sha256=native.sha256, fold=a.fold,
            audio_sha256=audio_hash, separation_sha256=separation_hash,
            views=VIEWS, separation_shifts=0, segment_seconds=5, overlap=.25,
            sr=SR, hop=HOP, cqt_crop_start=CQT_CROP_START, core_frames=1200, context_frames=100,
            reference=row['reference'], boundary_mask_seconds=.15)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        output = a.output/(key+'.npz')
        if not output.exists():
            x, sr = sf.read(path, dtype='float32', always_2d=True)
            validate_intervals(row['reference'], len(x)/sr)
            wav = torch.from_numpy(x.T.copy())
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            if sr != separator.samplerate:
                wav = AF.resample(wav, sr, separator.samplerate)
            ref = wav.mean(0)
            scale = ref.std()
            if scale > 1e-8:
                with torch.inference_mode():
                    sources = apply_model(separator, ((wav-ref.mean())/scale)[None],
                        device='cuda', split=True, segment=5, shifts=0,
                        overlap=.25, progress=False)[0].cpu()*scale+ref.mean()
                bass = sources[separator.sources.index('bass')]
                instrumental = sum(sources[i] for i, name in enumerate(separator.sources) if name != 'vocals')
            else:
                instrumental, bass = wav, torch.zeros_like(wav)
            signals = [wav, instrumental, bass]
            hs, availability = [], []
            with tempfile.TemporaryDirectory() as temp:
                for name, signal in zip(VIEWS, signals):
                    target = Path(temp)/(name+'.wav')
                    sf.write(target, signal.T.numpy(), separator.samplerate, subtype='FLOAT')
                    hidden, duration = native.features(target)
                    hs.append(hidden)
                    availability.append(float(signal.square().mean()) > 1e-12)
            if len({len(h) for h in hs}) != 1:
                raise ValueError('Unaligned native frame grids')
            availability[0] = True  # Original input remains a valid fallback even for silence.
            y = native.targets(row['reference'], len(hs[0]))
            times = np.arange(len(y))*HOP/SR
            mask = np.ones(len(y), bool)
            for interval in row['reference']:
                for boundary in (interval['start'], interval['end']):
                    mask &= np.abs(times-boundary) > .15
            temporary = output.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, hidden=np.stack(hs), targets=y,
                available=np.array(availability), consistency_mask=mask,
                duration=np.array(row['duration']), identity=np.array(json.dumps(identity)))
            temporary.replace(output)
        result = {k: v for k, v in row.items() if k not in ('reference', 'audio')}
        result.update(cache=output.name, fold=a.fold, identity=key,
                      encoder_sha256=native.sha256, reference=row['reference'])
        results.append(result)
        (a.output/'manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in results), encoding='utf-8')
        print(len(results), '/', len(rows), row['recording_id'], row['condition'], flush=True)
    torch.save(dict(state=native.head.state_dict(), encoder_sha256=native.sha256, feature_schema=FEATURE_SCHEMA,
                    fold=a.fold, views=list(VIEWS)), a.output/'native-head.pt')


if __name__ == '__main__':
    main()
