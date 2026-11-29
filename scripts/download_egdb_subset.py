"""Read a fixed research subset from a PUBLIC ZIP via HTTP byte ranges.

No full-archive MD5 claim: each entry is checked against the ZIP CRC32 and a
local SHA-256 is recorded. The archive is public CC BY 4.0, not access gated.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zlib
import zipfile

ROOT=Path(__file__).resolve().parents[1]/'datasets/robustness/egdb'
URL='https://zenodo.org/api/records/19789500/files/EGDB_FLAC_bundle.zip/content'
SIZE=135406622188


class PublicRangeFile(io.RawIOBase):
    """Seekable bounded reader for the public ZIP64 central directory."""
    def __init__(self,proxy,url=URL,size=SIZE):
        self.position=0
        self.url,self.size=url,size
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy} if proxy else None))
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        if whence not in (0,1,2):raise ValueError('Unknown seek mode')
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=self.position<=self.size:raise ValueError('Seek outside archive')
        return self.position
    def read(self,size=-1):
        size=self.size-self.position if size<0 else min(size,self.size-self.position)
        if size<=0:return b''
        if size>20*1024**2:raise ValueError('Refusing full archive download')
        start=self.position;end=start+size-1
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with self.opener.open(request,timeout=90) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                raise ValueError('Public server did not honor bounded directory read')
            data=response.read(size+1)
        if len(data)!=size:raise ValueError('Incomplete ZIP directory read')
        self.position+=size;return data


def entry(info,proxy,*,url=URL,archive_size=SIZE,root=ROOT):
    target=root/'subset'/info['name']
    if not target.resolve().is_relative_to((root/'subset').resolve()):raise ValueError('Unsafe ZIP name')
    if target.exists() and zlib.crc32(target.read_bytes())==info['crc']:return target
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy} if proxy else None))
    def read(start,size):
        end=start+size-1
        for attempt in range(4):
            try:
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with opener.open(request,timeout=90) as response:
                    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{archive_size}':
                        raise ValueError('Server did not honor bounded range')
                    data=response.read(size+1)
                if len(data)!=size:raise ValueError('Incomplete byte range')
                return data
            except Exception:
                if attempt==3:raise
    header=read(info['offset'],30)
    signature,version,flags,method,tm,dt,crc,compressed,original,name_len,extra_len=struct.unpack('<IHHHHHIIIHH',header)
    if signature!=0x04034b50 or flags&1:raise ValueError('Invalid or encrypted public entry')
    payload=read(info['offset']+30+name_len+extra_len,info['compressed'])
    data=payload if method==0 else zlib.decompress(payload,-15) if method==8 else None
    if data is None or len(data)!=info['size'] or zlib.crc32(data)!=info['crc']:
        raise ValueError('ZIP entry integrity mismatch')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    return target


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--proxy');parser.add_argument('--inspect',action='store_true');a=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    inventory_path=ROOT/'inventory.json'
    if not inventory_path.exists():
        with zipfile.ZipFile(PublicRangeFile(a.proxy)) as archive:
            inventory=[dict(name=f.filename,size=f.file_size,compressed=f.compress_size,
                crc=f.CRC,offset=f.header_offset) for f in archive.infolist()]
        inventory_path.write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    inventory=json.loads(inventory_path.read_text())
    by_name={r['name']:r for r in inventory}
    meta='EGDB-PG_flac_full/preset_to_amp_type.json'
    mapping=json.loads(entry(by_name[meta],a.proxy).read_text())
    print('Preset groups',dict(__import__('collections').Counter(mapping.values())),flush=True)
    if a.inspect:
        print(list(mapping.items())[:8]);return
    grouped={}
    for preset,category in sorted(mapping.items()):grouped.setdefault(category,[]).append(preset)
    seen=[preset for category in sorted(grouped) for preset in grouped[category][:2]]
    unseen=[grouped[category][2] for category in sorted(grouped)]
    split_ids={'train':[1,17,33,49,65,81,97,113,129,145], 'val':[161,193], 'test':[229,232,235,238]}
    selected=[]
    for split,ids in split_ids.items():
        for preset in seen+(unseen if split=='test' else []):
            for content in ids:
                name=f'EGDB-PG_flac_full/amplifier_rendered_audio/{preset}/{content}_output.flac'
                selected.append(dict(name=name,preset=preset,content=content,split=split,
                    domain='PG_seen' if preset in seen else 'PG_unseen',gain=mapping[preset]))
    for preset in ['low1','low2','mid1','mid2','high1','high2']:
        for content in split_ids['test']:
            selected.append(dict(name=f'EGDB-NDSP_flac/{preset}/{content}.flac',preset='NDSP_'+preset,
                content=content,split='test',domain='NDSP_unseen',gain=preset.rstrip('12')))
    protocol=dict(source='https://zenodo.org/records/19789500',license='CC BY 4.0',
        seen_presets=seen,unseen_presets=unseen,content_ids=split_ids,
        archived_md5_not_fully_verified='4c0e0801b966084002178d738c34f208',
        checksum_scope='per-entry ZIP CRC32 + local SHA256; NOT complete archive MD5',
        limitation='small fixed subset; numeric content IDs disjoint, underlying composition relations unknown')
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol_path=ROOT/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Subset protocol changed')
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    def fetch(row):
        path=entry(by_name[row['name']],a.proxy)
        result=dict(row,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),crc32=by_name[row['name']]['crc'])
        print('Verified',row['split'],row['preset'],row['content'],flush=True)
        return result
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,selected))
    (ROOT/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('COMPLETE',len(rows),'public audio files',flush=True)


if __name__=='__main__':main()
