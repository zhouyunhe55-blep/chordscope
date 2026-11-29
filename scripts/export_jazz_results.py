"""Verify local jazz feature experiment and export aggregates, never source features."""
import json
import importlib.metadata
import numpy as np
import torch
from training.robustness.jazz_annotations import OUT
from training.robustness.jazz_features import DATA
from training.robustness.jazz_train import MODELS
from training.robustness.native import ROOT
from training.robustness.next_data import save, sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    target=ROOT/'model_artifacts/jazz-adaptation-v1'
    target.mkdir(parents=True,exist_ok=True)
    manifest=read(DATA/'manifest.json'); protocol=read(OUT/'training-protocol.json')
    complete=read(MODELS/'complete.json'); report=read(OUT/'feature-test.json')
    assert sha(DATA/'manifest.json')==protocol['manifest_sha256']
    assert sha(OUT/'training-protocol.json')==complete['protocol_sha256']
    assert sha(MODELS/'complete.json')==report['selected_weights_sha256']
    groups={};alias_groups={};frames=0
    import re
    for row in manifest:
        assert groups.setdefault(row['tune'],row['split'])==row['split']
        # Additional conservative title-alias check, without changing sealed splits.
        alias=re.sub(r'\([^)]*\)|\bpart\s+\d+\b','',row['title'].lower())
        alias=re.sub(r'[^a-z0-9]','',alias.removeprefix('the '))
        alias_groups.setdefault(alias,set()).add(row['split'])
        path=DATA/row['cache'];assert sha(path)==row['cache_sha256']
        with np.load(path) as z:
            n=len(z['x']);frames+=n
            assert z['x'].shape==(n,49) and np.isfinite(z['x']).all()
            assert z['partial'].shape==(n,4)
            for k,size in enumerate([4,4,3,3]):
                values=z['partial'][:,k]
                assert ((values==-100)|((values>=0)&(values<size))).all()
                assert (values[z['root']==0]==0).all()
    alias_conflicts={k:sorted(v) for k,v in alias_groups.items() if len(v)>1}
    assert not alias_conflicts,alias_conflicts
    for entry in complete['roots']+complete['runs']:
        path=MODELS/entry['checkpoint'];assert sha(path)==entry['sha256']
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in state['state'].values())
    assert len(complete['roots'])==3 and len(complete['runs'])==9
    assert len(report['runs'])==9 and report['test_used_for_selection'] is False
    assert complete['root_optimizer_steps']+complete['extension_optimizer_steps']==8640
    qa=dict(recordings=len(manifest),frames=frames,tune_groups=len(groups),
        title_split_conflicts=0,additional_conservative_alias_conflicts=alias_conflicts,
        semantic_work_identity_exhaustively_verified=False,feature_and_weight_hashes_verified=True,
        finite_features_and_selected_weights=True,selected_root_checkpoints=3,selected_extension_checkpoints=9,
        total_optimizer_steps=8640,production_promoted=False,not_ChordFormer_finetuning=True)
    save(OUT/'export-qa.json',qa)
    for name in ['annotation-audit.json','degree-coverage.json','feature-summary.json','feature-protocol.json',
                 'training-protocol.json','feature-test.json','export-qa.json']:
        save(target/name,read(OUT/name))
    save(target/'checkpoints.json',complete)
    save(target/'feature-provenance.json',manifest)
    save(target/'environment.json',{n:importlib.metadata.version(n) for n in ['torch','numpy','scipy']})
    save(target/'provenance.json',dict(
        sources=['https://github.com/MTG/JAAH','https://github.com/MALerLab/JSIR'],
        authors='JAAH and JSIR authors; source revisions in annotation-audit.json',
        exported='own aggregate experiment results, source identifiers and checksums only',
        not_exported=['author NNLS feature arrays','source interval annotations','audio','checkpoint binaries'],
        source_report_sha256={n:sha(OUT/n) for n in ['feature-test.json','training-protocol.json','feature-summary.json']},
        interpretation='No physical extension precision, end-to-end accuracy or production gain established'))
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print(json.dumps(qa,indent=2))


if __name__=='__main__':main()
