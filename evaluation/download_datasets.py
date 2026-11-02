"""Resumable official Zenodo downloads, verified against repository MD5.
Keeps archives; never extracts the whole RWC collection on the 50 GB disk.
"""
import argparse,hashlib,json,shutil,subprocess,time,urllib.request,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--jazz-only',action='store_true');a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
records=[('22943963',['JazzSAMBA-catalog.zip','JazzSAMBA-sync.zip'])]
if not a.jazz_only: records.append(('17177919',['RWC-CGJPR.zip']))
report=[]
for rid,names in records:
 d=json.load(urllib.request.urlopen('https://zenodo.org/api/records/'+rid,timeout=60))
 (a.root/(rid+'.metadata.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2))
 for item in sorted(d['files'],key=lambda x: names.index(x['key']) if x['key'] in names else 999):
  if item['key'] not in names:continue
  target=a.root/item['key']; partial=target.with_suffix(target.suffix+'.part')
  if not target.exists():
   needed=item['size']-(partial.stat().st_size if partial.exists() else 0)
   if shutil.disk_usage(a.root).free<needed+3*1024**3:raise SystemExit('insufficient space; keep 3 GiB free')
   subprocess.run(['curl','--fail','--location','--retry-all-errors','--retry','30','--retry-delay','10','--connect-timeout','30','--speed-limit','1024','--speed-time','120','--continue-at','-','--output',str(partial),item['links']['self']],check=True)
   partial.rename(target)
  h=hashlib.md5()
  with target.open('rb') as f:
   while chunk:=f.read(8*1024**2):h.update(chunk)
  expected=item['checksum'];valid=target.stat().st_size==item['size'] and 'md5:'+h.hexdigest()==expected
  entry=dict(record=rid,file=item['key'],bytes=target.stat().st_size,checksum=expected,valid=valid,checked_at=time.time());report.append(entry)
  (a.root/'download-report.json').write_text(json.dumps(report,indent=2))
  if not valid:raise SystemExit('checksum mismatch: '+item['key'])
  with zipfile.ZipFile(target) as z:
   (a.root/(target.stem+'.contents.txt')).write_text('\n'.join(z.namelist()))
   # Extract only small licenses/catalogs; keep source archives unchanged.
   for info in z.infolist():
    if info.file_size<2*1024**2 and ('license' in info.filename.lower() or target.name=='JazzSAMBA-catalog.zip'):
     dest=(a.root/'catalog'/target.stem/info.filename).resolve()
     if not dest.is_relative_to((a.root/'catalog').resolve()):raise ValueError('unsafe archive member')
     if not info.is_dir():dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(info))
  print(json.dumps(entry),flush=True)
