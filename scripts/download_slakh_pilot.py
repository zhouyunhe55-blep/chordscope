"""Bounded, CRC-verified public BabySlakh prototype acquisition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path
import urllib.request
import zipfile
from scripts.download_egdb_subset import PublicRangeFile,entry

ROOT=Path(__file__).resolve().parents[1]/'datasets/robustness/babyslakh'
RECORD='https://zenodo.org/api/records/4603844'


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--proxy');p.add_argument('--inspect',action='store_true');p.add_argument('--audio-only',action='store_true');p.add_argument('--workers',type=int,choices=[1,2,3,4],default=2);a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    metadata=ROOT/'record.json'
    if not metadata.exists():
        op=urllib.request.build_opener(urllib.request.ProxyHandler({'https':a.proxy} if a.proxy else None))
        with op.open(RECORD,timeout=60) as r:metadata.write_text(json.dumps(json.load(r),indent=2))
    record=json.loads(metadata.read_text());source=next(f for f in record['files'] if f['key']=='babyslakh_16k.zip')
    ip=ROOT/'inventory.json'
    if not ip.exists():
        with zipfile.ZipFile(PublicRangeFile(a.proxy,source['links']['self'],source['size'])) as z:
            rows=[dict(name=f.filename,size=f.file_size,compressed=f.compress_size,crc=f.CRC,offset=f.header_offset) for f in z.infolist()]
        ip.write_text(json.dumps(rows,indent=2))
    inventory=[r for r in json.loads(ip.read_text()) if not r['name'].startswith('__MACOSX/')]
    jobs=[] if a.audio_only else [r for r in inventory if r['name'].endswith(('metadata.yaml','.mid'))]
    if not a.inspect:
        # Prototype only: whole mixes and active stems of the first six compositions.
        jobs += [r for r in inventory if any(f'Track{i:05d}/' in r['name'] for i in range(1,7)) and r['name'].endswith('.wav')]
    def fetch(r):
        for attempt in range(6):
            try:
                path=entry(r,a.proxy,url=source['links']['self'],archive_size=source['size'],root=ROOT);break
            except urllib.error.HTTPError as e:
                if e.code not in (429,502,503,504) or attempt==5:raise
                delay=min(45,10*(attempt+1));print('Public server backoff',e.code,delay,flush=True);time.sleep(delay)
        print('Verified',r['name'],flush=True)
        return dict(name=r['name'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),crc32=r['crc'],bytes=r['size'])
    with ThreadPoolExecutor(max_workers=a.workers) as pool:files=list(pool.map(fetch,jobs))
    (ROOT/('audio-manifest.json' if a.audio_only else 'metadata-manifest.json' if a.inspect else 'manifest.json')).write_text(json.dumps(dict(
        source='https://zenodo.org/records/4603844',license='CC BY 4.0',files=files,
        checksum_scope='ZIP entry CRC32 and local SHA256, not full archive MD5',
        scope='first six compositions audio only' if a.audio_only else '20 compositions MIDI/metadata; first six compositions audio' if not a.inspect else 'MIDI/metadata only'),indent=2))
    print('COMPLETE',len(files),flush=True)


if __name__=='__main__':main()
