"""Publish a completed run's best checkpoint as a portable CPU serving artifact."""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import uuid
import torch
from .adapters import digest,write
from .predict import ARTIFACT_VERSION,load_artifact
from .vocabulary import VERSION,QUALITIES


def _activate_directory(destination, final):
    """Publish a complete serving copy without requiring Windows symlink privileges."""
    destination=Path(destination).resolve();final=Path(final).resolve()
    if final.parent!=destination/'releases':raise ValueError('Release outside destination')
    current=destination/'current'
    marker='.chordscope-release'
    if current.exists() and not current.is_symlink():
        if getattr(current,'is_junction',lambda:False)() or not (current/marker).is_file():
            raise ValueError('Current release directory is not managed by ChordScope')
        if {p.name for p in current.iterdir()}-{'weights.pt','manifest.json',marker}:
            raise ValueError('Unexpected files in current release directory')
    stage=Path(tempfile.mkdtemp(prefix='.current-',dir=destination))
    previous=None
    def remove_copy(path):
        if path.parent.resolve()!=destination or path.is_symlink() or getattr(path,'is_junction',lambda:False)():
            raise ValueError('Unsafe serving-copy cleanup path')
        shutil.rmtree(path)
    try:
        for name in ('weights.pt','manifest.json'):shutil.copy2(final/name,stage/name)
        (stage/marker).write_text(final.name,encoding='ascii')
        load_artifact(stage)
        if current.exists() or current.is_symlink():
            previous=destination/('.previous-'+uuid.uuid4().hex)
            current.replace(previous)
        try:stage.replace(current)
        except BaseException:
            if previous is not None:previous.replace(current)
            previous=None
            raise
    finally:
        if stage.exists():remove_copy(stage)
    if previous is not None:
        if previous.is_symlink():previous.unlink()
        else:remove_copy(previous)


def publish(run,destination):
    run=Path(run).resolve();destination=Path(destination).resolve()
    if destination==run or destination.is_relative_to(run):raise ValueError('Release directory must be outside the training run')
    status=json.loads((run/'status.json').read_text())
    if status.get('state')!='completed':raise ValueError('Training is not complete')
    summary=json.loads((run/'summary.json').read_text())
    state=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    config=state['config']
    if state['signature']!=summary['signature'] or config['vocabulary_version']!=VERSION or config['qualities']!=QUALITIES:
        raise ValueError('Checkpoint provenance or vocabulary mismatch')
    if not math.isfinite(state['best']) or abs(state['best']-summary['best_validation_loss'])>1e-7 or state['epoch']>summary['epochs_completed']:
        raise ValueError('Checkpoint metrics mismatch')
    if config['architecture'] not in ('context-mlp-v1','root-relative-mlp-v2') or config['feature_version']!='fft-chroma-bass-v1':raise ValueError('Unsupported model architecture')
    destination.mkdir(parents=True,exist_ok=True);releases=destination/'releases';releases.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.release-',dir=destination) as tmp:
        stage=Path(tmp);torch.save(state['model'],stage/'weights.pt')
        checksum=digest(stage/'weights.pt');model_id='lightweight-'+checksum[:16]
        manifest=dict(artifact_version=ARTIFACT_VERSION,model_id=model_id,checkpoint='weights.pt',checkpoint_sha256=checksum,
                      architecture=config['architecture'],context=config['context'],hidden=config['hidden'],dropout=config.get('dropout',.1),qualities=QUALITIES,
                      selection_metric=summary.get('selection_metric','validation_loss'),selection_score=summary.get('best_selection_score'),
                      feature_version=config['feature_version'],vocabulary_version=VERSION,
                      feature_code_sha256=digest(Path(__file__).resolve().parents[1]/'backend/app/acoustic.py'),
                      training_signature=state['signature'],training_implementation_sha256=config['implementation_sha256'],
                      best_epoch=state['epoch'],epochs_completed=summary['epochs_completed'],best_validation_loss=state['best'],
                      independent_test_evaluated=summary['test_evaluated'],created_at=datetime.now(timezone.utc).isoformat(),
                      limitations=['Root/no-chord and 15 chord families only; no bass or extension prediction.','Requires human review; independent held-out recognition accuracy not established.'])
        write(stage/'manifest.json',manifest);load_artifact(stage)
        final=releases/checksum
        if final.exists():load_artifact(final)
        else:shutil.move(str(stage),str(final))
    current=destination/'current'
    if os.name=='nt' or (current/'.chordscope-release').is_file():
        _activate_directory(destination,final)
        return manifest
    if current.exists() and not current.is_symlink():raise ValueError('Current release path must be a symlink')
    temp=destination/'current.tmp'
    if temp.is_symlink():temp.unlink()
    elif temp.exists():raise ValueError('Unexpected release pointer temporary file')
    temp.symlink_to(Path('releases')/checksum,target_is_directory=True);temp.replace(current)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    print(json.dumps(publish(a.run,a.destination)))

if __name__=='__main__':main()
