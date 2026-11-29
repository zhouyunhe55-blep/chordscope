"""Fetch the pinned author SoundFont and license; no global system changes."""
import argparse
import hashlib
import urllib.request
from training.robustness.native import ROOT
from training.robustness.next_data import save,sha

REVISION='684543d5e5efaef08d02be50dcda8d552478fa60'
FILES={'GeneralUser-GS.sf2':'9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe',
    'documentation/LICENSE.txt':'7b32efefdf95ce38a043799f0659853ddc00fbaa14d8c50f0aca16b9b8b405be'}


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--proxy');a=p.parse_args()
    target=ROOT/'datasets/robustness/complex-soundfont';target.mkdir(exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':a.proxy} if a.proxy else None))
    files=[]
    for name,expected in FILES.items():
        path=target/name.split('/')[-1]
        if not path.exists() or sha(path)!=expected:
            with opener.open(f'https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/{REVISION}/{name}',timeout=120) as r:data=r.read()
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('SoundFont author file checksum mismatch')
            path.write_bytes(data)
        files.append(dict(name=path.name,sha256=expected))
    save(target/'provenance.json',dict(source='https://github.com/mrbumpy409/GeneralUser-GS',revision=REVISION,files=files))
    print('Verified pinned SoundFont and author license')


if __name__=='__main__':main()
