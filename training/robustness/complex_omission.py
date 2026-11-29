"""Held-out fifth-omission stress cases, including genuinely simple alternatives."""
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from . import complex_data
from .complex_catalog import OUT,candidates
from .next_data import save,sha

DIRECTORY=OUT/'omission-data'


def omission(row):
    row=copy.deepcopy(row);event=row['events'][0]
    root=min(n['pitch'] for n in event['notes'])%12
    notes=[n for n in event['notes'] if n['pitch']%12!=(root+7)%12]
    if len(notes)==len(event['notes']):return None
    event['notes']=notes
    event['candidates']=list(dict.fromkeys(event['candidates']+candidates([n['pitch'] for n in notes])))
    row['original_id']=row['id'];row['id']+='-omit5'
    row['symbolic_fingerprint']=hashlib.sha256(json.dumps(row['events'],sort_keys=True).encode()).hexdigest()
    row['omission']='perfect fifth removed from primary chord; intended harmony and observed pitch-set alternatives retained'
    return row


def prepare(row):
    complex_data.DATA=DIRECTORY
    return complex_data.prepare(row)


def main():
    DIRECTORY.mkdir(exist_ok=True)
    rows=[r for r in json.loads((complex_data.DATA/'manifest.json').read_text()) if r['split']=='test']
    jobs=[r for row in rows if (r:=omission(row)) is not None]
    with ProcessPoolExecutor(max_workers=3,initializer=complex_data.initialize) as pool:results=list(pool.map(prepare,jobs,chunksize=4))
    save(DIRECTORY/'manifest.json',results)
    save(OUT/'omission-protocol.json',dict(cases=len(results),source_manifest_sha256=sha(complex_data.DATA/'manifest.json'),
        used_for_training=False,only_held_out_arrangements=True,
        ambiguity='intended harmony is not unique audio truth; exact observed simple alternatives accepted',
        unavailable_cases='families without a perfect fifth are excluded',production_changed=False))
    print('Omission stress cases',len(results),flush=True)


if __name__=='__main__':main()
