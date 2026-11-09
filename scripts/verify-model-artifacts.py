#!/usr/bin/env python3
"""Verify the versioned lightweight artifacts without importing PyTorch."""
import hashlib
import json
from pathlib import Path


def verify(root):
    root=Path(root).resolve()
    index=json.loads((root/'model_artifacts/checksums.json').read_text())
    checked=[]
    for item in index['artifacts']:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root/'model_artifacts'):
            raise ValueError('Artifact outside model_artifacts')
        if path.stat().st_size!=item['bytes']:
            raise ValueError('Artifact size mismatch: '+item['path'])
        sha=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                sha.update(block)
        if sha.hexdigest()!=item['sha256']:
            raise ValueError('Artifact checksum mismatch: '+item['path'])
        checked.append(item['path'])
    manifest=json.loads((root/'model_artifacts/lightweight/manifest.json').read_text())
    weight=next(x for x in index['artifacts'] if x['path']=='model_artifacts/lightweight/weights.pt')
    if manifest['checkpoint_sha256']!=weight['sha256']:
        raise ValueError('Serving manifest does not match weight checksum')
    return dict(verified=True,files=len(checked),training_checkpoints=sum(p.endswith('.pt') and 'training-checkpoints/' in p for p in checked),model_id=manifest['model_id'])


if __name__=='__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]),indent=2))
