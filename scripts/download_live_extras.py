"""Fetch the three fixed public audience tracks for the cross-venue diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

CASES=[('gd77-04-30.moore.minches.17952.sbeok.shnf','gd1977-04-30d1t06.mp3','Mama Tried'),
       ('gd77-05-09.aud.maizner.vernon.8036.sbeok.shnf','gd77-05-09d3t05.mp3','Not Fade Away'),
       ('gd1978-07-08.fob.knight.motb-0068.91766.flac16','gd1978-07-08.motb.0068.d1t06.mp3','El Paso')]


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--proxy');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/'datasets/robustness/live';root.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':args.proxy} if args.proxy else None))
    rows=[]
    for archive,name,title in CASES:
        meta=root/(archive+'-metadata.json')
        if not meta.exists():
            with opener.open('https://archive.org/metadata/'+archive,timeout=60) as response:
                result=json.load(response)
            if result.get('is_dark') or result['metadata'].get('access-restricted-item'):
                raise ValueError('Archive reports restricted access')
            meta.write_text(json.dumps(result,indent=2),encoding='utf-8')
        result=json.loads(meta.read_text(encoding='utf-8'))
        info=next(f for f in result['files'] if f['name']==name)
        target=root/name
        if not target.exists() or hashlib.md5(target.read_bytes()).hexdigest()!=info['md5']:
            temporary=target.with_suffix('.partial')
            with opener.open('https://archive.org/download/'+archive+'/'+name,timeout=90) as response:
                temporary.write_bytes(response.read())
            if hashlib.md5(temporary.read_bytes()).hexdigest()!=info['md5']:raise ValueError('Archive MD5 mismatch')
            temporary.replace(target)
        rows.append(dict(archive=archive,track=name,title=title))
        print('Verified',name,flush=True)
    (root/'additional-cases.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__':main()
