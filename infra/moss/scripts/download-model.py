#!/usr/bin/env python3
"""Download a fixed MOSS revision through HF mirror, optionally using aria2."""
import argparse, json, os, shutil, subprocess
from dataclasses import asdict,is_dataclass
from pathlib import Path
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('HF_HOME','/root/autodl-tmp/chordscope/cache/huggingface')
from huggingface_hub import HfApi, snapshot_download
root=Path('/root/autodl-tmp/chordscope')
repo='OpenMOSS-Team/MOSS-Music-8B-Instruct'
revision='fce7f8304e96cc2d3398b8106456cbb2ecec3139'
p=argparse.ArgumentParser(); p.add_argument('--aria2',action='store_true'); args=p.parse_args()
manifest_path=root/'reports/model-manifest.json'
if manifest_path.exists():
 manifest=json.loads(manifest_path.read_text())
 if manifest['repo_id']!=repo or manifest['revision']!=revision:
  raise RuntimeError('Existing manifest differs from pinned model revision')
else:
 info=HfApi().model_info(repo,revision=revision,files_metadata=True)
 manifest={'repo_id':repo,'revision':info.sha,'endpoint':os.environ['HF_ENDPOINT'],
   'files':[{'path':s.rfilename,'size':s.size,'lfs':(asdict(s.lfs) if is_dataclass(s.lfs) else dict(s.lfs)) if s.lfs else None} for s in info.siblings]}
 manifest_path.parent.mkdir(parents=True,exist_ok=True)
 manifest_path.write_text(json.dumps(manifest,indent=2))
model=root/'models/MOSS-Music-8B-Instruct'
if args.aria2:
 if not shutil.which('aria2c'): raise RuntimeError('Install aria2 first, or omit --aria2')
 lines=[]
 for item in manifest['files']:
  dest=model/item['path']
  if dest.is_file() and dest.stat().st_size==item['size'] and not Path(str(dest)+'.aria2').exists(): continue
  lines.extend([f"{os.environ['HF_ENDPOINT']}/{repo}/resolve/{revision}/{item['path']}",f'  dir={dest.parent}',f'  out={dest.name}'])
  lfs=item.get('lfs')
  if isinstance(lfs,dict) and lfs.get('sha256'): lines.append(f"  checksum=sha-256={lfs['sha256']}")
 if lines:
  spec=root/'scripts/model-download.aria2'; spec.write_text('\n'.join(lines)+'\n')
  subprocess.run(['aria2c','-c','-x','16','-s','16','-j','4','--file-allocation=none','--max-tries=8','--retry-wait=3','-i',str(spec)],check=True)
else:
 snapshot_download(repo,revision=revision,local_dir=str(model),max_workers=4)
subprocess.run([os.sys.executable,str(root/'scripts/verify-model.py')],check=True)
print('DOWNLOAD_COMPLETE',flush=True)
