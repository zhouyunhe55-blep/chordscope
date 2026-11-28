"""Fetch official GuitarSet ZIP members with HTTP ranges and ZIP CRC checks.

Requires annotation.zip from download_robustness_data.py. This is a selective
download, not a full-archive MD5 verification; the provenance distinguishes them.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile


class RemoteArchive(io.RawIOBase):
    def __init__(self, opener, url, size):
        self.opener, self.url, self.size, self.position = opener, url, size, 0
        self.downloaded = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return position

    def read(self, size=-1):
        start = self.position
        end = min(self.size, start+size if size >= 0 else self.size)-1
        if end < start:
            return b''
        request = urllib.request.Request(self.url+'?range='+str(start)+'-'+str(end),
            headers={'Range': f'bytes={start}-{end}'})
        with self.opener.open(request, timeout=90) as response:
            expected = f'bytes {start}-{end}/{self.size}'
            if response.status != 206 or response.headers.get('Content-Range') != expected:
                raise ValueError('Server did not honor exact byte range: '+str(response.headers))
            content = response.read(end-start+2)
        if len(content) != end-start+1:
            raise ValueError('Truncated range response')
        self.position += len(content)
        self.downloaded += len(content)
        return content


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--dataset', type=Path, default=Path('datasets/robustness/guitarset'))
    p.add_argument('--per-group', type=int, default=1)
    p.add_argument('--proxy')
    a = p.parse_args()
    if a.per_group < 1:
        p.error('per-group must be positive')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': a.proxy} if a.proxy else None))
    paths = sorted((a.dataset/'original').rglob('*_comp.jams'))
    selected, counts, players = [], {}, {}
    for path in paths:
        group = path.stem.split('_')[1].split('-')[0]
        player = path.stem.split('_')[0]
        if counts.get(group, 0) < a.per_group and player not in players.get(group, set()):
            selected.append(path.stem+'_mix.wav')
            counts[group] = counts.get(group, 0)+1
            players.setdefault(group, set()).add(player)
    if len(counts) != 15:
        raise ValueError('Expected all 15 composition groups')
    url = 'https://zenodo.org/api/records/3371780/files/audio_mono-pickup_mix.zip/content'
    remote = RemoteArchive(opener, url, 683145360)
    receipt = []
    with zipfile.ZipFile(remote) as z:
        for name in selected:
            matches = [i for i in z.infolist() if Path(i.filename).name == name]
            if len(matches) != 1:
                raise ValueError('ZIP member not found: '+name)
            info = matches[0]
            target = a.dataset/'original'/name
            if not target.exists() or target.stat().st_size != info.file_size:
                data = z.read(info)  # ZipFile verifies the member CRC here.
                target.write_bytes(data)
            with target.open('rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            receipt.append(dict(member=info.filename, crc32=info.CRC, bytes=info.file_size, sha256=sha))
            print('Selected', name, flush=True)
    (a.dataset/'pilot-provenance.json').write_text(json.dumps(dict(
        source='https://zenodo.org/records/3371780', license='CC BY 4.0',
        verification='Official archive central directory plus member CRC; no full archive MD5',
        members=receipt, downloaded_bytes=remote.downloaded), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
