"""Fixed CC BY 4.0 paired electric-guitar subset from the official author record."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
from pathlib import Path
import urllib.request
import zipfile
from scripts.download_egdb_subset import PublicRangeFile,entry

ROOT=Path(__file__).resolve().parents[1]/'datasets/robustness/guitar-techs'
RECORD='https://zenodo.org/api/records/14963133'


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--proxy');a=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    meta=ROOT/'metadata.json'
    if not meta.exists():
        op=urllib.request.build_opener(urllib.request.ProxyHandler({'https':a.proxy} if a.proxy else None))
        with op.open(RECORD,timeout=60) as response:meta.write_text(json.dumps(json.load(response),indent=2))
    metadata=json.loads(meta.read_text());jobs=[]
    qualities=['maj','min','7','Maj7','m7']
    protocol=dict(source='https://zenodo.org/records/14963133',license='CC BY 4.0',
        selection='P1 Set1 training, P1 Set2 validation, P2 Set1 held-out player and amp',
        qualities=qualities,annotation_source='original synchronized per-string MIDI; no model-generated labels',
        checksum_scope='ZIP-entry CRC32 + local SHA256, not full archive MD5',
        independent_live_concert_ground_truth=False)
    protocol_path=ROOT/'paired-protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Paired protocol changed')
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for archive in ['P1_chords.zip','P2_chords.zip']:
        source=next(f for f in metadata['files'] if f['key']==archive)
        inventory_path=ROOT/(archive+'.inventory.json')
        if not inventory_path.exists():
            with zipfile.ZipFile(PublicRangeFile(a.proxy,source['links']['self'],source['size'])) as z:
                values=[dict(name=f.filename,size=f.file_size,compressed=f.compress_size,crc=f.CRC,offset=f.header_offset) for f in z.infolist()]
            inventory_path.write_text(json.dumps(values,indent=2))
        inventory={r['name']:r for r in json.loads(inventory_path.read_text())}
        player=archive[:2];sets=['Set1','Set2'] if player=='P1' else ['Set1']
        for voicing in sets:
            split='test' if player=='P2' else 'val' if voicing=='Set2' else 'train'
            for quality in qualities:
                group=voicing+'_'+quality
                names=[f'{player}_chords/midi/midi_{group}.mid']+[
                    f'{player}_chords/audio/{view}/{view}_{group}.wav' for view in ['directinput','micamp']]
                for name in names:
                    jobs.append(dict(info=inventory[name],source=source,player=player,voicing=voicing,
                        quality=quality,split=split))
    def download(job):
        source=job['source'];path=entry(job['info'],a.proxy,url=source['links']['self'],archive_size=source['size'],root=ROOT)
        r={k:v for k,v in job.items() if k not in ('info','source')}
        r.update(name=job['info']['name'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            crc32=job['info']['crc'],source_archive=source['key'])
        print('Verified',r['split'],r['name'],flush=True);return r
    with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(download,jobs))
    (ROOT/'paired-manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('COMPLETE',len(result),'paired audio/MIDI entries',flush=True)


if __name__=='__main__':main()
