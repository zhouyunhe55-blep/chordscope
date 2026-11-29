"""Separate sixths from actual13 symbols without changing frozen training data."""
from collections import Counter,defaultdict
import re
from training.robustness.jazz_annotations import OUT,jaah_rows,jsir_rows,targets
from training.robustness.next_data import save


def main():
    result=defaultdict(Counter)
    for row in jaah_rows()+jsir_rows():
        for event in row['intervals']:
            t=targets(event['label']);body=t['label'].split(':',1)[-1].split('/')[0];seconds=event['end']-event['start']
            if t['partial'][3]>0:result[row['dataset']]['explicit_ninth_seconds']+=seconds
            if t['partial'][4]>0:result[row['dataset']]['explicit_eleventh_seconds']+=seconds
            if t['partial'][5]>0:
                role='thirteenth' if re.search(r'(?<!\d)[b#]?13(?!\d)',body) else 'sixth' if re.search(r'(?<!\d)[b#]?6(?!\d)',body) else 'unspecified_sixth_thirteenth'
                result[row['dataset']]['explicit_'+role+'_seconds']+=seconds
    save(OUT/'degree-coverage.json',dict(summary={k:dict(v) for k,v in result.items()},
        scope='original annotations/JSIR valid regions before boundary exclusion; not acoustic tone-duration truth',
        frozen_training_data_changed=False))
    print({k:dict(v) for k,v in result.items()},flush=True)


if __name__=='__main__':main()
