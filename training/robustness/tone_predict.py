"""Explicit experimental tone-adapted prediction with bounded native windows."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .native import Native, SIZES, HOP, SR
from .tone import ToneModel, tone_statistics, TONE_SCHEMA


def predict(audio, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location='cuda')
    native = Native(0)
    if state['feature_schema'] != TONE_SCHEMA or state['encoder_sha256'] != native.sha256:
        raise ValueError('Incompatible tone checkpoint')
    model = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, state['method']).cuda().eval()
    model.load_state_dict(state['state'], strict=True)
    x, duration = native.cqt(audio)
    output = []
    with torch.no_grad():
        for start in range(0, len(x), 1200):
            end = min(len(x), start+1200)
            left, right = max(0, start-100), min(len(x), end+100)
            prefix = torch.as_tensor(native.prefix(x[left:right]), device='cuda')[None]
            stats = tone_statistics(torch.as_tensor(x[left:right], device='cuda')[None])
            output.append(model(prefix, stats)[0, start-left:end-left])
        logits = torch.cat(output)
        labels = native.decode([part.softmax(-1).cpu().numpy() for part in logits.split(SIZES, -1)])
    chords = []
    for i, label in enumerate(labels):
        start, end = i*HOP/SR, min(duration, (i+1)*HOP/SR)
        if end <= start:
            continue
        if chords and chords[-1]['label'] == label:
            chords[-1]['end'] = end
        else:
            chords.append(dict(start=start, end=end, label=label, needs_review=True))
    if not chords:
        raise ValueError('No predicted intervals')
    chords[-1]['end'] = duration
    with Path(checkpoint).open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(engine='chordformer_tone_experimental', duration=duration, chords=chords,
        method=state['method'], checkpoint_sha256=sha, encoder_sha256=native.sha256,
        best_epoch=state['best_epoch'], feature_schema=TONE_SCHEMA,
        quality_status='experimental_needs_review', warnings=['not_validated_on_real_live_audio'])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = predict(a.audio, a.checkpoint)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),chords=len(result['chords']))))


if __name__ == '__main__':
    main()
