import hashlib,json
from pathlib import Path
root=Path('/root/autodl-tmp/chordscope')
manifest=json.loads((root/'reports/model-manifest.json').read_text())
checks=[]
for item in manifest['files']:
    p=root/'models/MOSS-Music-8B-Instruct'/item['path']
    check={'file':item['path'],'exists':p.is_file(),'size_ok':p.is_file() and p.stat().st_size==item['size']}
    lfs=item.get('lfs')
    if p.is_file() and isinstance(lfs,dict) and lfs.get('sha256'):
        digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        check.update(sha256=digest,sha256_ok=digest==lfs['sha256'])
    checks.append(check)
valid=all(c['exists'] and c['size_ok'] and c.get('sha256_ok',True) for c in checks)
report={'revision':manifest['revision'],'valid':valid,'checks':checks}
(root/'reports/model-verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'valid':valid,'files':len(checks)}))
raise SystemExit(0 if valid else 1)
