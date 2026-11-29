"""Publish expansion provenance and QA, without source audio/MIDI or binary caches."""
import importlib.metadata
import json
from training.robustness.band100 import SOURCE,OUT
from training.robustness.native import ROOT
from training.robustness.next_data import save,sha


def main():
    target=ROOT/'model_artifacts/band100-v2';target.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','summary.json','quality-audit.json']:
        value=json.loads((OUT/name).read_text());value['source_report_sha256']=sha(OUT/name);save(target/name,value)
    for name in ['protocol-v2.json','selection-v2.json','manifest-v2.json','deduplication-v2.json']:
        value=json.loads((SOURCE/name).read_text());save(target/('download-'+name),value)
    rows=json.loads((OUT/'manifest.json').read_text())
    for r in rows:
        if sha(OUT/r['cache'])!=r['cache_sha256']:raise ValueError('Cache changed after verification')
    # Full interval references remain in the local sealed manifest.
    save(target/'composition-manifest.json',[{k:v for k,v in r.items() if k!='reference'} for r in rows])
    save(target/'environment.json',{p:importlib.metadata.version(p) for p in ['numpy','scipy','librosa','pretty_midi','mido','torch','soundfile']})
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print('Exported verified',len(rows),'composition records; no media or cache files',flush=True)


if __name__=='__main__':main()
