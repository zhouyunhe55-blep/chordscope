"""Watch known archives, verify MD5, and write an honest download status.
Run detached alongside aria2; pending archives are never treated as usable.
"""
import argparse,hashlib,json,time,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--progress',type=Path);a=p.parse_args()
entries=[('22943963','JazzSAMBA-catalog.zip'),('22943963','JazzSAMBA-sync.zip'),('17177919','RWC-CGJPR.zip')]
verified={}
for iteration in range(7*24*60):
 status=[]
 for record,name in entries:
  meta=a.root/(record+'.json')
  if not meta.exists():continue
  item=next(x for x in json.loads(meta.read_text())['files'] if x['key']==name)
  final=a.root/name;partial=a.root/(name+'.part');source=final if final.exists() else partial
  state=dict(file=name,expected_bytes=item['size'],logical_size_bytes=source.stat().st_size if source.exists() else 0,allocated_bytes=source.stat().st_blocks*512 if source.exists() else 0,state='pending')
  if name in verified:state=verified[name]
  elif source.exists() and source.stat().st_size==item['size'] and not Path(str(source)+'.aria2').exists():
   h=hashlib.md5()
   with source.open('rb') as f:
    while chunk:=f.read(8*1024**2):h.update(chunk)
   state['state']='verified' if 'md5:'+h.hexdigest()==item['checksum'] else 'checksum_failed'
   state['checksum']=item['checksum']
   if state['state']=='verified':
    if source!=final:source.rename(final)
    with zipfile.ZipFile(final) as z:
     (a.root/(name+'.contents.txt')).write_text('\n'.join(z.namelist()))
    if a.progress:
     with a.progress.open('a') as out:out.write('\n- 数据自动校验：'+name+' 已完成 MD5 和大小核验；尚未代表完成标注对齐或评测。\n')
   verified[name]=state
  status.append(state)
 (a.root/'status.json').write_text(json.dumps({'updated_at':time.time(),'files':status},indent=2))
 if len(verified)==len(entries):break
 time.sleep(60)
