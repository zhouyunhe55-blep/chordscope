"""Source-label coverage before any jazz fine-tuning; never invent missing audio."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import numpy as np
from training.robustness.jazz_annotations import OUT,SOURCE,jaah_rows,jsir_rows,targets
from training.robustness.next_data import save,sha


def main():
    OUT.mkdir(parents=True,exist_ok=True);all_rows=jaah_rows()+jsir_rows();summary={}
    for dataset in ['JAAH','JSIR']:
        rows=[r for r in all_rows if r['dataset']==dataset];counts=Counter();heads={h:Counter() for h in ['seventh','ninth','eleventh','thirteenth']};qualities=Counter()
        for r in rows:
            counts[r['split']+'_recordings']+=1
            for e in r['intervals']:
                seconds=e['end']-e['start'];t=targets(e['label']);counts['annotated_seconds']+=seconds;counts['events']+=1
                if t['root']==-100:counts['unparsed_seconds']+=seconds
                else:counts['root_labeled_seconds']+=seconds
                if t['quality']>=0:counts['quality_labeled_seconds']+=seconds
                qualities[t['label'].split(':',1)[-1].split('/')[0]]+=seconds
                for k,head in enumerate(heads,2):
                    a=t['partial'][k]
                    heads[head]['explicit_positive_seconds' if a>0 else 'known_N_negative_seconds' if a==0 else 'unknown_seconds']+=seconds
        revision=subprocess.check_output(['git','-C',str(SOURCE/dataset.lower()),'rev-parse','HEAD'],text=True).strip()
        summary[dataset]=dict(recordings=len(rows),tunes=len({r['tune'] for r in rows}),source_revision=revision,
            counts=dict(counts),head_coverage={k:dict(v) for k,v in heads.items()},quality_seconds=dict(qualities),
            local_feature_files=sum(bool(r['features']) and Path(r['features']).exists() for r in rows),
            local_original_audio_files=sum(bool(r.get('audio_expected')) and Path(r['audio_expected']).exists() for r in rows))
    overlaps=sorted({r['tune'] for r in all_rows if r['dataset']=='JAAH'}&{r['tune'] for r in all_rows if r['dataset']=='JSIR'})
    save(OUT/'annotation-audit.json',dict(summary=summary,shared_normalized_tunes=overlaps,
        shared_tunes_share_split=True,split='fixed normalized-title hash, 70/15/15; no score-based resplitting',
        audio_access='JSIR YouTube probe requires sign-in verification; no bypass attempted',
        high_extension_absence_not_inferred_from_unwritten_labels=True,
        no_audio_reconstructed_from_chroma=True,production_model_changed=False))
    save(OUT/'annotation-manifest.json',all_rows)
    for k,v in summary.items():print(k,json.dumps({x:v[x] for x in ['recordings','tunes','counts','head_coverage','local_feature_files','local_original_audio_files']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
