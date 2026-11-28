"""Verified native ChordFormer bridge; features and heads retain native semantics."""
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT/'vendor/ChordFormer'
HEADS = ('triad', 'bass', 'seventh', 'ninth', 'eleventh', 'thirteenth')
SIZES = (73, 13, 4, 4, 3, 3)
HOP = 512
SR = 22050
CQT_CROP_START = 18  # Native SHIFT_HIGH (6) * SHIFT_STEP (3), not SHIFT_LOW.
FEATURE_SCHEMA = 'native-cqt18-hidden256-v2'
IGNORE = -100


@contextlib.contextmanager
def vendor_context():
    old = Path.cwd()
    sys.path.insert(0, str(VENDOR)) if str(VENDOR) not in sys.path else None
    os.chdir(VENDOR)
    try:
        yield
    finally:
        os.chdir(old)


class Native:
    def __init__(self, fold=0):
        if fold not in range(5):
            raise ValueError('Fold must be 0..4')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for native ChordFormer extraction')
        torch.set_num_threads(4)
        self.fold = fold
        name = f'chordformer_head16(1.0,1.0)_s{fold}.best.sdict'
        p = VENDOR/'cache_data'/name
        expected = json.loads((ROOT/'model_artifacts/chordformer/manifest.json').read_text(encoding='utf-8'))['weight_hashes'][name]
        with p.open('rb') as f:
            self.sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
        if self.sha256 != expected:
            raise ValueError('Untrusted checkpoint')
        with vendor_context(), contextlib.redirect_stdout(sys.stderr):
            from confor_head16 import ChordNet
            from complex_chord import Chord
            self.chord = Chord
            self.net = ChordNet(None).cuda().eval()
            # Only deserialize the checkpoint after checking its trusted SHA-256.
            state = torch.load(p, map_location='cuda', weights_only=False)
            self.net.load_state_dict(state['net'], strict=True)
            del state
        self.head = copy.deepcopy(self.net.chordfor.output_layer).eval()
        for param in self.net.parameters():
            param.requires_grad_(False)

    def features(self, path):
        x, duration = self.cqt(path)
        return self.hidden(x), duration

    def cqt(self, path):
        import librosa
        audio, sr = librosa.load(path, sr=SR, mono=True)
        if not len(audio):
            raise ValueError('Empty audio')
        cqt = np.abs(librosa.hybrid_cqt(audio, sr=sr, bins_per_octave=36,
                      fmin=librosa.note_to_hz('F#0'), n_bins=288, tuning=None,
                      hop_length=HOP)).astype(np.float32)
        x = librosa.amplitude_to_db(cqt, ref=np.max).T[:, CQT_CROP_START:CQT_CROP_START+252]
        return x.astype(np.float32), len(audio)/sr

    def prefix(self, x):
        """Frozen first-three-layer output for one explicitly bounded window."""
        if x.ndim != 2 or x.shape[1] != 252 or not 1 <= len(x) <= 1400:
            raise ValueError('Prefix window must have 1..1400 frames and 252 bins')
        captured = []
        hook = self.net.chordfor.conformer_layers[-1].register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone()))
        try:
            with torch.inference_mode():
                self.net(torch.as_tensor(x, device='cuda')[None])
            return captured.pop()[:, 0].cpu().numpy().astype(np.float32)
        finally:
            hook.remove()

    def hidden(self, x):
        captured = []
        def capture(module, args):
            captured.append(args[0].detach())
        hook = self.net.chordfor.output_layer.register_forward_pre_hook(capture)
        result = []
        try:
            with torch.inference_mode():
                for start in range(0, len(x), 1200):
                    end = min(start+1200, len(x))
                    left, right = max(0, start-100), min(len(x), end+100)
                    self.net(torch.as_tensor(x[left:right], device='cuda')[None])
                    result.append(captured.pop()[0, start-left:end-left].cpu().numpy())
        finally:
            hook.remove()
        return np.concatenate(result).astype(np.float32)

    def targets(self, intervals, frames):
        times = np.arange(frames)*HOP/SR
        y = np.full((frames, 6), IGNORE, np.int64)
        for interval in intervals:
            label = interval['label']
            if label == 'X':
                continue
            try:
                value = self.chord(label).to_numpy().astype(np.int64)
            except Exception as exc:
                raise ValueError('Unparseable reference '+label) from exc
            # Native bass head uses index 0 for N, then absolute pitch + 1.
            value[1] = value[1]+1 if value[1] >= -1 else IGNORE
            for k, size in enumerate(SIZES):
                if not 0 <= value[k] < size:
                    value[k] = IGNORE
            y[(times >= interval['start']) & (times < interval['end'])] = value
        return y

    def decode(self, probabilities):
        with vendor_context():
            from extractors.xhmm_ismir import XHMMDecoder
            return XHMMDecoder(template_file='data/full_chord_list.txt').decode(
                [np.maximum(p, 1e-8) for p in probabilities], np.ones(len(probabilities[0]), dtype=int))


def probabilities(head, hidden):
    logits = head(hidden)
    return [part.softmax(-1) for part in logits.split(SIZES, dim=-1)]
