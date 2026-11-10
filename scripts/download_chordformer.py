from pathlib import Path
import concurrent.futures,urllib.request,hashlib,json
root=Path(__file__).resolve().parents[1]/'vendor/ChordFormer/cache_data';root.mkdir(parents=True,exist_ok=True)
hashes=['2c496ad69036bd58e59a78ec1f42f60c23840c20553f08c8dd8f93b0711f5c57','c6072f4237bc64472bb0efc5e6ced5a8e76b15fd5a171d6b250fe88029d6647d','239a96e76da24c0d654739d2657e1f8341dd649cb052ce90437b4b22a8ff6e51','0e04b933293ad7cb6895c91a63aa6940832adb46a1b895e77afd3d837a24af1b','e46e18ff3f2b3f8bef8446b744f4b544d4e6d98cf937ae2b98d42bb22b3da906']
def get(i):
 name=f'chordformer_head16(1.0,1.0)_s{i}.best.sdict';path=root/name
 if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==hashes[i]:return
 opener=urllib.request.build_opener(urllib.request.ProxyHandler())
 url='https://raw.githubusercontent.com/mwaseemrandhawa/ChordFormer/3da11c078c802b3f5a2ff0f6f8ec184a41537844/cache_data/'+name
 with opener.open(url,timeout=180) as r,path.with_suffix('.partial').open('wb') as out:
  while b:=r.read(1024**2):out.write(b)
 temp=path.with_suffix('.partial');assert hashlib.sha256(temp.read_bytes()).hexdigest()==hashes[i],name;temp.replace(path);print('verified fold',i,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(get,range(5)))
(root/'checksums.json').write_text(json.dumps(dict(zip([f'chordformer_head16(1.0,1.0)_s{i}.best.sdict' for i in range(5)],hashes)),indent=2))
