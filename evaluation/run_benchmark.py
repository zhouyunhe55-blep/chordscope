"""Serial MOSS benchmark adapter. Dry-run by default; never fabricates predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app.chords import parse
from prepare_clips import file_hash

PROMPT = '请转录这段音乐的和弦，包含每个和弦的起止时间和名称。'


def run(manifest, output, model_url, revision, execute=False):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(schema_version='1.0', model_revision=revision, model_url=model_url, prompt_version='native-onset-v1', parser_version='rock-jazz-v1', sampling_params=dict(max_new_tokens=2048, temperature=0), clips=len(rows), manifest_sha256=file_hash(manifest), execute=execute)
    (output/'run.json').write_text(json.dumps(plan, indent=2))
    if not execute:
        return dict(state='dry_run', clips=len(rows), model_requests=0)
    if not revision or revision == 'unverified':
        raise ValueError('Supply the actual deployed model revision')
    # No proxy: the MOSS endpoint normally runs on the same server.
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(model_url.rstrip('/')+'/health', timeout=5) as r:
        if r.status != 200:
            raise ValueError('Model unavailable')
    for row in rows:
        source = Path(row['processed_audio'])
        if file_hash(source) != row['output_sha256']:
            raise ValueError('Prepared clip changed')
        duration = row['end']-row['start']
        identity = dict(plan, execute=True, output_sha256=row['output_sha256'], recording_id=row['recording_id'], start=row['start'], end=row['end'])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        destination = output/(key+'.prediction.json')
        if destination.exists():
            continue
        request = urllib.request.Request(model_url.rstrip('/')+'/generate', data=json.dumps(dict(text=PROMPT, audio_data=str(source), sampling_params=plan['sampling_params'])).encode(), headers={'Content-Type':'application/json'})
        started = time.monotonic()
        # Any network/timeout failure stops the run. Never retry uncertain GPU work automatically.
        with client.open(request, timeout=600) as r:
            response = json.load(r)
        (output/(key+'.raw.json')).write_text(json.dumps(response, ensure_ascii=False, indent=2))
        result = dict(label_space='chordscope-canonical-v1', chords=parse(response.get('text',''), duration), duration=duration, elapsed_seconds=time.monotonic()-started, clip=row, provenance=identity, quality_status='needs_review')
        temp = destination.with_suffix('.tmp')
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temp.replace(destination)
    return dict(state='completed', clips=len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model-url', default='http://127.0.0.1:30000')
    p.add_argument('--model-revision', default='unverified')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    print(json.dumps(run(a.manifest, a.output, a.model_url, a.model_revision, a.execute)))

if __name__ == '__main__':
    main()
