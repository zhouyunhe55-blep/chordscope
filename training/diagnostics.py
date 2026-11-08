"""Audit train/validation sources and target distributions without opening test labels."""
from collections import Counter,defaultdict
import argparse
import json
import math
from pathlib import Path
from .vocabulary import QUALITIES,IGNORE
from .adapters import digest,write


def js_divergence(a,b):
    keys=set(a)|set(b);sa=sum(a.values());sb=sum(b.values())
    if not sa or not sb:return None
    result=0
    for key in keys:
        x=a.get(key,0)/sa;y=b.get(key,0)/sb;m=(x+y)/2
        if x:result+=.5*x*math.log2(x/m)
        if y:result+=.5*y*math.log2(y/m)
    return result


def audit(data,output,verify_audio=False,data_root=None):
    data=Path(data);metadata=json.loads((data/'metadata.json').read_text());root=Path(data_root or metadata['data_root']).resolve()
    splits={};groups=defaultdict(set);audio_splits=defaultdict(set);warnings=[]
    for split in ('train','val'):
        rows=[json.loads(s) for s in (data/(split+'.jsonl')).read_text().splitlines() if s.strip()]
        sources=defaultdict(lambda:dict(recordings=0,audio_seconds=0,annotated_seconds=0,root_seconds=Counter(),family_seconds=Counter(),masked_family_seconds=0,masked_family_reasons=Counter(),unsupported_labels=Counter(),adjustments=Counter()))
        for row in rows:
            if row['split']!=split or not row['training_ready'] or row['issues']:raise ValueError('Unsafe manifest row')
            groups[row['group_id']].add(split);audio_splits[row['audio_sha256']].add(split)
            key=row['dataset']+'|'+row['style'];stats=sources[key]
            stats['recordings']+=1;stats['audio_seconds']+=row['duration']
            high=0
            for e in row['intervals']:
                if not 0<=e['start']<e['end']<=row['duration'] or e['start']<high:raise ValueError('Invalid interval')
                high=e['end'];seconds=e['end']-e['start'];stats['annotated_seconds']+=seconds
                if e['root_target']!=IGNORE:stats['root_seconds'][str(e['root_target'])]+=seconds
                if e['quality_target']!=IGNORE:stats['family_seconds'][QUALITIES[e['quality_target']]]+=seconds
                else:
                    stats['masked_family_seconds']+=seconds
                    reasons=['no_chord'] if e['root_target']==12 else [x for x in e.get('losses',[]) if x.startswith('family_masked') or x in ('parse_failed','unknown_reference')]
                    for reason in reasons or ['unspecified']:stats['masked_family_reasons'][reason]+=seconds
                if e['root_target']==IGNORE:stats['unsupported_labels'][e['raw_label']]+=seconds
            for adjustment in row['adjustments']:stats['adjustments'][adjustment['reason']]+=1
            if verify_audio:
                path=(root/row['audio']).resolve()
                if not path.is_relative_to(root) or digest(path)!=row['audio_sha256']:raise ValueError('Audio identity mismatch')
        splits[split]=dict(recordings=len(rows),manifest_sha256=digest(data/(split+'.jsonl')),sources=dict(sources))
    if any(len(v)>1 for v in [*groups.values(),*audio_splits.values()]):raise ValueError('Split leakage')
    comparisons={}
    for source in set(splits['train']['sources'])|set(splits['val']['sources']):
        train=splits['train']['sources'].get(source,{});val=splits['val']['sources'].get(source,{})
        comparisons[source]=dict(family_distribution_js_bits=js_divergence(train.get('family_seconds',{}),val.get('family_seconds',{})),
                                 validation_families_absent_in_training=sorted(set(val.get('family_seconds',{}))-set(train.get('family_seconds',{}))))
        if val.get('recordings',0)<3:warnings.append(source+': fewer than three independent validation recordings')
    report=dict(splits=splits,distribution_shift=comparisons,no_train_val_group_or_audio_overlap=True,test_labels_read=False,
                audio_hashes_checked=verify_audio,warnings=warnings+['Distribution shifts are diagnostic, not proof of wrong labels.','Do not randomize frames across partitions to improve scores.'])
    write(Path(output),report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--verify-audio',action='store_true');p.add_argument('--data-root',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.data,a.output,a.verify_audio,a.data_root)))

if __name__=='__main__':main()
