"""Run a preregistered larger multi-seed ablation without loading test targets."""
import hashlib
import json
from pathlib import Path
import time
import torch
from .native import Native, ROOT
from .tone_train import train,load


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    data_root=ROOT/'runs/robustness/large-data-v1'
    manifest=ROOT/'runs/robustness/large-cache-v1/manifest.jsonl'
    output=ROOT/'runs/robustness/large-models-v1';output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((data_root/'protocol.json').read_text())
    if (output/'training-complete.json').exists():raise ValueError('Training experiment already complete')
    fingerprint=sha(manifest)
    frozen=dict(protocol=protocol,cache_manifest_sha256=fingerprint,started_unix=time.time(),
        test_targets_loaded=False,checkpoint_selection='validation loss only')
    (output/'protocol.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    torch.set_num_threads(4)
    loaded=load(manifest,{'train','val'})
    print('Loaded only train/val',len(loaded[0]),'condition views',flush=True)
    native=Native(0);reports=[]
    for seed in protocol['seeds']:
        for method in protocol['methods']:
            target=output/str(seed)
            print('START',seed,method,flush=True)
            report=train(manifest,target,method,protocol['epochs'],protocol['steps_per_epoch'],
                         seed,loaded=loaded,native=native)
            reports.append(dict(seed=seed,method=method,best_epoch=report['best_epoch'],
                checkpoint=(target/(method+'.pt')).relative_to(output).as_posix(),
                checkpoint_sha256=sha(target/(method+'.pt'))))
            torch.cuda.empty_cache()
    if sha(manifest)!=fingerprint:raise ValueError('Cache manifest changed during training')
    (output/'training-complete.json').write_text(json.dumps(dict(runs=reports,
        cache_manifest_sha256=fingerprint,completed_unix=time.time(),
        test_targets_loaded=False,total_optimizer_steps=len(reports)*protocol['epochs']*protocol['steps_per_epoch']),
        indent=2),encoding='utf-8')
    print('COMPLETE',len(reports),'runs',flush=True)


if __name__=='__main__':main()
