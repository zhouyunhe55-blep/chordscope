"""Fetch pinned public SheetSage2 snapshots and verify LFS model SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REPOSITORY = 'm-a-p/SheetSage2'
REVISION = 'b83c3d79a6d98bcffaf8f9ed112c90aa887887bc'
BASE_REPOSITORY = 'm-a-p/MERT-v2-FullSong'
BASE_REVISION = 'd8ba1c745e733b3908ce6ad16ebeb17ac7600a42'


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(opener, url, path, expected=None):
    if path.is_file() and (not expected or checksum(path) == expected):
        return
    temporary = path.with_suffix(path.suffix+'.partial')
    for attempt in range(4):
        start = temporary.stat().st_size if temporary.exists() else 0
        request = urllib.request.Request(url, headers={'Range': f'bytes={start}-'} if start else {})
        try:
            with opener.open(request, timeout=90) as response:
                mode = 'ab' if start and response.status == 206 else 'wb'
                if mode == 'ab' and not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise ValueError('Unexpected resume offset')
                count = start if mode == 'ab' else 0
                with temporary.open(mode) as output:
                    while block := response.read(4*1024**2):
                        output.write(block)
                        count += len(block)
                        if count//(128*1024**2) != (count-len(block))//(128*1024**2):
                            print(path.parent.name, path.name, round(count/1024**2), 'MiB', flush=True)
            if expected and checksum(temporary) != expected:
                temporary.unlink()
                raise ValueError('Weight checksum mismatch: '+path.name)
            temporary.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', type=Path, default=Path('cache/sheetsage2'))
    p.add_argument('--proxy')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': a.proxy} if a.proxy else None))
    snapshots = []
    for repo, revision, directory in [(REPOSITORY, REVISION, 'model'), (BASE_REPOSITORY, BASE_REVISION, 'base')]:
        metadata = json.load(opener.open('https://huggingface.co/api/models/'+repo+'/revision/'+revision+'?blobs=true', timeout=45))
        destination = a.output/directory
        destination.mkdir(exist_ok=True)
        files = {}
        for entry in metadata['siblings']:
            name = entry['rfilename']
            if '/' in name or not name.endswith(('.py', '.json', '.txt', '.md', '.safetensors')):
                continue
            path = destination/name
            expected = entry.get('lfs', {}).get('sha256')
            download(opener, 'https://huggingface.co/'+repo+'/resolve/'+revision+'/'+name, path, expected)
            files[name] = dict(sha256=checksum(path), bytes=path.stat().st_size)
        snapshots.append(dict(repository=repo, revision=revision, directory=directory, files=files))
        print('Verified', repo, revision, flush=True)
    config = json.loads((a.output/'model/config.json').read_text(encoding='utf-8'))
    if config['base_model_revision'] != BASE_REVISION or config['base_model_sha256'] != snapshots[1]['files']['model.safetensors']['sha256']:
        raise ValueError('Pinned parent does not match the adapter configuration')
    (a.output/'manifest.json').write_text(json.dumps(dict(license='CC BY-NC 4.0',
        status='local_research_comparison_only', snapshots=snapshots), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
