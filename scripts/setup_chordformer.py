"""Install the pinned upstream source, compatibility patch and verified weights."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'model_artifacts/chordformer/manifest.json').read_text(encoding='utf-8'))
source=ROOT/'vendor/ChordFormer'
patch=ROOT/'scripts/chordformer-compat.patch'


def git(*args,check=True):
    return subprocess.run(['git','-C',str(source),*args],check=check,capture_output=True,text=True)


if not source.exists():
    source.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','clone',manifest['source'],str(source)],check=True)
    git('checkout','--detach',manifest['source_commit'])
elif git('rev-parse','HEAD').stdout.strip()!=manifest['source_commit']:
    raise SystemExit('Existing vendor checkout differs from pinned revision; preserve it and inspect before setup.')
if git('apply','--reverse','--check',str(patch),check=False).returncode:
    git('apply','--check',str(patch))
    git('apply',str(patch))
subprocess.run([sys.executable,str(ROOT/'scripts/download_chordformer.py')],cwd=ROOT,check=True)
print('ChordFormer source and weights are ready.')
