"""Build a local playable review of the two new routes and matched controls."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from training.robustness.native import ROOT
from training.robustness.next_data import OUT,save


def main():
    source=ROOT/'runs/robustness/large-live-v1';target=OUT/'review';target.mkdir(exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text())
    for row in manifest['cases']:
        for name in [row['audio'],row['proxy']]:
            destination=target/name
            if not destination.exists():shutil.copy2(source/name,destination)
    shutil.copy2(source/'manifest.json',target/'manifest.json')
    report=json.loads((OUT/'live-test.json').read_text())
    save(target/'report.json',report)
    for name in ['C0','learned_remix','frequency_plain','frequency_tone']:
        destination=target/'predictions'/name;destination.mkdir(parents=True,exist_ok=True)
        for path in (OUT/'live-predictions'/name).glob('*.json'):shutil.copy2(path,destination/path.name)
    subprocess.run([sys.executable,'-m','scripts.render_live_audit','--directory',str(target)],cwd=ROOT,check=True)


if __name__=='__main__':main()
