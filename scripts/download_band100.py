"""Pinned, per-file verified Slakh-redux mixtures/MIDI; never fetch the 104GB tar."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from training.robustness.next_data import save,sha

ROOT=Path(__file__).resolve().parents[1]/'datasets/robustness/slakh100-v1'
REPO='J1mmymm/MIMuT_Data_v2'
REV='3a62b3a1c8bb263a6a6ac37559070339ddb81080'
PREFIX='data/Slakh2100_redux/'
INDEX_URL='https://zenodo.org/records/14009687/files/slakh_index_2100-redux.json?download=1'
INDEX_MD5='7eaefceadb16f1d3621b5dce4b7867c3'


def verified(data,row):
    if len(data)!=row['size']:return False
    if row.get('lfs'):return hashlib.sha256(data).hexdigest()==row['lfs']['oid']
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==row['oid']


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--proxy');p.add_argument('--workers',type=int,default=4,choices=[1,2,3,4]);a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    def request(url):
        for attempt in range(7):
            try:
                op=urllib.request.build_opener(urllib.request.ProxyHandler({'https':a.proxy} if a.proxy else None))
                with op.open(url,timeout=120) as r:return r.read()
            except (urllib.error.URLError,TimeoutError) as e:
                if attempt==6:raise
                delay=min(45,5*(attempt+1));print('Retry',delay,str(e)[:120],flush=True);time.sleep(delay)
    def tree(path):
        return json.loads(request(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{path}?recursive=true&limit=1000'))
    index=ROOT/'mirdata-index.json'
    if not index.exists():index.write_bytes(request(INDEX_URL))
    if hashlib.md5(index.read_bytes()).hexdigest()!=INDEX_MD5:raise ValueError('Independent mirdata index checksum mismatch')
    selection=ROOT/'selection.json'
    if selection.exists():selected=json.loads(selection.read_text())
    else:
        selected=[]
        for split,count in [('train',80),('validation',10),('test',10)]:
            # Nonrecursive directory list; all selected IDs exclude the BabySlakh first20.
            values=json.loads(request(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{PREFIX}{split}?limit=1000'))
            folders=sorted(x['path'] for x in values if x['type']=='directory' and int(x['path'].rsplit('Track',1)[1])>20)
            if len(folders)<count:raise ValueError('Insufficient pinned composition directories')
            selected.extend(dict(path=path,split='val' if split=='validation' else split) for path in folders[:count])
        save(selection,selected)
    protocol=dict(source='https://zenodo.org/records/4599666',mirror='https://huggingface.co/datasets/'+REPO,
        revision=REV,license_original='CC BY 4.0',selection='first80 train, first10 validation, first10 test; exclude original IDs1-20',
        download='mixture FLAC, metadata, all_src MIDI and per-rendered-stem MIDI; stem audio inventory only',
        verification='LFS SHA256 or Git blob SHA1 from pinned mirror tree; local SHA256 for all files',
        official_archive_md5_verified=False,training_started=False,selection_sha256=sha(selection))
    pp=ROOT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Expansion protocol changed')
    save(pp,protocol)
    def track(row):
        folder=ROOT/'subset'/row['path'].removeprefix(PREFIX);folder.mkdir(parents=True,exist_ok=True)
        inventory=folder/'remote-tree.json'
        if inventory.exists():items=json.loads(inventory.read_text())
        else:items=tree(row['path']);save(inventory,items)
        wanted=[r for r in items if r['type']=='file' and (r['path'].endswith(('mix.flac','metadata.yaml','all_src.mid')) or '/MIDI/' in r['path'] and r['path'].endswith('.mid'))]
        files=[]
        for item in wanted:
            relative=item['path'].removeprefix(row['path']+'/');path=folder/relative
            if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Unsafe remote path')
            data=path.read_bytes() if path.exists() else None
            if data is None or not verified(data,item):
                data=request(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{item["path"]}?download=true')
                if not verified(data,item):raise ValueError('Remote content hash mismatch: '+item['path'])
                path.parent.mkdir(exist_ok=True);partial=path.with_suffix(path.suffix+'.part');partial.write_bytes(data);partial.replace(path)
            files.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                upstream_lfs_sha256=item.get('lfs',{}).get('oid'),upstream_git_oid=item['oid']))
        if not any(r['path']=='mix.flac' for r in files):raise ValueError('Mixture missing')
        result=dict(row,directory=str(folder.relative_to(ROOT)).replace('\\','/'),files=files)
        save(folder/'download.json',result);print('Verified composition',row['split'],folder.name,len(files),'files',flush=True)
        return result
    with ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(track,selected))
    if len(rows)!=100:raise ValueError('Initial expansion must contain exactly100 candidates')
    save(ROOT/'manifest.json',dict(protocol=protocol,compositions=rows,
        downloaded_bytes=sum(f['bytes'] for r in rows for f in r['files'])))
    # Preserve the rejected initial candidate selection; never overwrite its provenance.
    from training.robustness.band100 import fingerprint
    import pretty_midi
    import yaml
    old=ROOT.parent/'babyslakh/subset/babyslakh_16k'
    if len(list(old.glob('*/metadata.yaml')))!=20 or len(list(old.glob('*/all_src.mid')))!=20:
        raise ValueError('Prior BabySlakh20 metadata/MIDI required for overlap checking')
    old_uuids={yaml.safe_load(p.read_text())['UUID'] for p in old.glob('*/metadata.yaml')}
    old_fingerprints={fingerprint(pretty_midi.PrettyMIDI(str(p))) for p in old.glob('*/all_src.mid')}
    seen={};accepted=[];excluded=[]
    def unique(row):
        folder=ROOT/row['directory'];meta=yaml.safe_load((folder/'metadata.yaml').read_text())
        fp=fingerprint(pretty_midi.PrettyMIDI(str(folder/'all_src.mid')))
        keys=[('uuid',meta['UUID']),('midi_sha256',sha(folder/'all_src.mid')),('normalized_notes',fp)]
        reason='previous_babyslakh' if meta['UUID'] in old_uuids or fp in old_fingerprints else None
        collisions=[seen[k] for k in keys if k in seen]
        if reason or collisions:
            excluded.append(dict(path=row['path'],split=row['split'],reason=reason or 'duplicate_composition',
                retained_paths=sorted(set(collisions))));return False
        for k in keys:seen[k]=row['path']
        return True
    # Keep evaluation identities stable; remove training copies of held-out pieces.
    for split in ['test','val','train']:
        for row in rows:
            if row['split']==split and unique(row):accepted.append(row)
    attempted={r['path'] for r in rows}
    for split,count in [('test',10),('val',10),('train',80)]:
        official='validation' if split=='val' else split
        missing=count-sum(r['split']==split for r in accepted)
        if not missing:continue
        values=json.loads(request(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{PREFIX}{official}?limit=1000'))
        candidates=sorted(v['path'] for v in values if v['type']=='directory' and v['path'] not in attempted and int(v['path'].rsplit('Track',1)[1])>20)
        for path in candidates:
            row=track(dict(path=path,split=split));attempted.add(path)
            if unique(row):accepted.append(row);missing-=1
            if not missing:break
        if missing:raise ValueError('Insufficient distinct compositions after deduplication')
    accepted.sort(key=lambda r:({'train':0,'val':1,'test':2}[r['split']],r['path']))
    final_selection=[dict(path=r['path'],split=r['split']) for r in accepted]
    save(ROOT/'selection-v2.json',final_selection)
    final_protocol=dict(protocol,selection='first80 distinct train,10 validation,10 test; evaluation retained before removing training duplicates',
        selection_sha256=sha(ROOT/'selection-v2.json'),revision='v2 composition-fingerprint deduplication',
        original_candidate_selection_sha256=sha(selection))
    save(ROOT/'protocol-v2.json',final_protocol)
    save(ROOT/'deduplication-v2.json',dict(initial_candidates=100,final_compositions=len(accepted),excluded=excluded,
        identity_checks=['UUID','all_src MIDI SHA256','normalized harmonic note fingerprint ignoring global transpose and leading silence'],
        preserved_evaluation_before_training=True,composition_relatedness_not_exhaustively_guaranteed=True))
    save(ROOT/'manifest-v2.json',dict(protocol=final_protocol,compositions=accepted,
        downloaded_bytes=sum(f['bytes'] for r in accepted for f in r['files'])))
    print('COMPLETE v2',len(accepted),'distinct source compositions;',len(excluded),'excluded candidates',flush=True)


if __name__=='__main__':main()
