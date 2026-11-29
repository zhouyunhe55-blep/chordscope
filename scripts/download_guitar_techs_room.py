"""Fetch matching ego/exo microphone audio (stored as MP3 in video folders)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from scripts.download_egdb_subset import entry

ROOT=Path(__file__).resolve().parents[1]/'datasets/robustness/guitar-techs'


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--proxy');a=parser.parse_args()
    meta=json.loads((ROOT/'metadata.json').read_text());jobs=[]
    for player,sets in [('P1',['Set1','Set2']),('P2',['Set1'])]:
        source=next(f for f in meta['files'] if f['key']==player+'_chords.zip')
        inventory={r['name']:r for r in json.loads((ROOT/(source['key']+'.inventory.json')).read_text())}
        for voicing in sets:
            for quality in ['maj','min','7','Maj7','m7']:
                for view in ['ego','exo']:
                    name=f'{player}_chords/video/{view}/{view}_{voicing}_{quality}.mp3'
                    jobs.append((source,inventory[name],dict(name=name,player=player,voicing=voicing,
                        quality=quality,view=view,split='test' if player=='P2' else 'val' if voicing=='Set2' else 'train')))
    def fetch(job):
        source,info,row=job
        path=entry(info,a.proxy,url=source['links']['self'],archive_size=source['size'],root=ROOT)
        print('Verified',row['name'],flush=True)
        return dict(row,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),crc32=info['crc'])
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,jobs))
    (ROOT/'room-manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('COMPLETE',len(rows),'matching room audio files',flush=True)


if __name__=='__main__':main()
