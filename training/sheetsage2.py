"""Pinned offline SheetSage2 chord adapter, run in its separate environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def chord_intervals(text, duration):
    """Keep missing predictions explicit as X instead of guessing N or a chord."""
    import mir_eval.chord
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Duration must be positive and finite')
    result, cursor = [], 0.
    for line in text.splitlines():
        if not line.strip():
            continue
        start, end, label = line.split(maxsplit=2)
        start, end = float(start), float(end)
        if not np.isfinite([start, end]).all() or start < -1e-4 or end < start or end > duration+.01:
            raise ValueError('Invalid external model interval')
        start, end = max(0., start), min(duration, end)
        if start < cursor-1e-4:
            raise ValueError('Overlapping external model intervals')
        if abs(start-cursor) <= 1e-4:
            start = cursor
        if start > cursor+1e-4:
            result.append(dict(start=cursor, end=start, label='X', raw_label=None, parse_status='missing_prediction'))
        if end <= start:
            continue
        raw = label
        try:
            mir_eval.chord.encode(label, reduce_extended_chords=True)
            status = 'supported'
        except Exception:
            label, status = 'X', 'unsupported'
        result.append(dict(start=max(start, cursor), end=end, label=label, raw_label=raw, parse_status=status))
        cursor = end
    if cursor < duration:
        result.append(dict(start=cursor, end=duration, label='X', raw_label=None, parse_status='missing_prediction'))
    return result


class SheetSage2:
    def __init__(self, snapshot=ROOT/'cache/sheetsage2', window=30.):
        snapshot = Path(snapshot).resolve()
        manifest = json.loads((snapshot/'manifest.json').read_text(encoding='utf-8'))
        for item in manifest['snapshots']:
            for name, info in item['files'].items():
                path = snapshot/item['directory']/name
                with path.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != info['sha256']:
                        raise ValueError('Pinned SheetSage2 file checksum mismatch: '+name)
        cache = ROOT/'cache/hf-sheetsage2'
        cache.mkdir(exist_ok=True)
        os.environ['HF_HOME'] = str(cache)
        os.environ['HF_MODULES_CACHE'] = str(cache/'modules')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        from transformers import AutoModel
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for this local comparison configuration')
        torch.set_num_threads(4)
        self.model = AutoModel.from_pretrained(str(snapshot/'model'),
            base_model_path=str(snapshot/'base'), trust_remote_code=True,
            local_files_only=True, torch_dtype=torch.bfloat16).eval().to('cuda')
        if not 1 <= window <= 300:
            raise ValueError('Invalid local inference window')
        self.model.hparams.input_audio_length = window
        self.manifest, self.window = manifest, window

    def predict(self, audio):
        import torch
        import transformers
        started = time.monotonic()
        x, sr = sf.read(audio, dtype='float32', always_2d=True)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError('Empty or non-finite audio')
        duration = len(x)/sr
        with torch.inference_mode():
            result = self.model.transcribe(x.T, sampling_rate=sr,
                prompts=['timestamp', 'key', 'chord_full'], dtype='bf16',
                overlap_seconds=0., lookahead_seconds=0.)
        text = result['labs'].get('chord', '')
        return dict(engine='sheetsage2_ar', quality_status='experimental_needs_review',
            duration=duration, chords=chord_intervals(text, duration), raw_text=text,
            elapsed_seconds=round(time.monotonic()-started, 3),
            runtime=dict(python=__import__('sys').version, torch=torch.__version__,
                         transformers=transformers.__version__, numpy=np.__version__),
            inference=dict(window_seconds=self.window, overlap=0, prompts=['timestamp','key','chord_full'],
                           official_paper_protocol=False),
            snapshots=[{k:v for k,v in r.items() if k != 'files'} for r in self.manifest['snapshots']],
            warnings=['local_compatibility_environment_not_official_paper_protocol',
                      'not_validated_as_distortion_robust', 'CC_BY_NC_4_0_weights'])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--snapshot', type=Path, default=ROOT/'cache/sheetsage2')
    a = p.parse_args()
    model = SheetSage2(a.snapshot)
    result = model.predict(a.audio)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(a.output), duration=result['duration'], chords=len(result['chords']),
                         elapsed_seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
