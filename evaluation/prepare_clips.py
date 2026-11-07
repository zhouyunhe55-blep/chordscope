"""Materialize bounded mono 24 kHz pilot clips without GPU or model calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

VERSION = 'mono24k-clip-v1'


def resolve_audio(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Audio path escapes dataset root')
    return path


def materialize(root, clips, output, ffmpeg, limit):
    import soundfile as sf
    output.mkdir(parents=True, exist_ok=True)
    completed = []
    source_hashes = {}
    for clip in clips[:limit]:
        start, end = clip['start'], clip['end']
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end or end-start > 30:
            raise ValueError('Clip must be finite and at most 30 seconds')
        source = resolve_audio(root, clip['audio'])
        if end > sf.info(str(source)).duration + 1e-6:
            raise ValueError('Clip exceeds source duration')
        # Verify source identity once per recording, before trusting cached clips.
        if source not in source_hashes:
            source_hashes[source] = file_hash(source)
        if clip['audio_sha256'] != source_hashes[source]:
            raise ValueError('Source hash mismatch')
        identity = dict(version=VERSION, source_sha256=clip['audio_sha256'], start=start, end=end)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        target, receipt = output / (key + '.wav'), output / (key + '.json')
        cached = json.loads(receipt.read_text()) if receipt.exists() else {}
        if not target.exists() or cached.get('output_sha256') != file_hash(target):
            if shutil.disk_usage(output).free < 100 * 1024**2:
                raise ValueError('Less than 100 MiB free')
            with tempfile.TemporaryDirectory(dir=output) as temp:
                wav = Path(temp) / 'clip.wav'
                subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-ss', str(start), '-i', str(source), '-t', str(end-start), '-vn', '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le', str(wav)], check=True, timeout=60, capture_output=True)
                info = sf.info(str(wav))
                if info.samplerate != 24000 or info.channels != 1 or abs(info.duration-(end-start)) > 0.05:
                    raise ValueError('Unexpected decoded clip metadata')
                wav.replace(target)
            cached = dict(identity, output_sha256=file_hash(target))
            temp = receipt.with_suffix('.tmp')
            temp.write_text(json.dumps(cached, indent=2))
            temp.replace(receipt)
        completed.append(dict(clip, processed_audio=str(target.resolve()), preprocessing=identity, output_sha256=cached['output_sha256']))
    tmp = output / 'clips.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(x)+'\n' for x in completed))
    tmp.replace(output / 'clips.jsonl')
    return completed


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--limit', type=int, default=30)
    a = p.parse_args()
    if a.limit < 1:
        p.error('--limit must be positive')
    clips = [json.loads(s) for s in a.plan.read_text().splitlines() if s.strip()]
    print(json.dumps({'prepared': len(materialize(a.root, clips, a.output, a.ffmpeg, a.limit))}))

if __name__ == '__main__':
    main()
