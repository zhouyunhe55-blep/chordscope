"""Freeze a larger composition-disjoint GuitarSet protocol with real mic audio.

Each complete comp performance is split without overlap into <=24-second pieces.
All pieces, microphone views, and effect variants stay in the same split.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from .augment import apply
from .prepare import validate_intervals, validate_splits

ROOT=Path(__file__).resolve().parents[2]
OUTPUT=ROOT/'runs/robustness/large-data-v1'
EXCLUDED={'04_BN3-154-E_comp','04_Jazz1-200-B_comp'}
TEST={'BN3','Funk3','Jazz2','Rock2','SS3'}
VAL={'BN2','Funk2'}
SEEDS=[20261129,20261130,20261131]


def split(group):
    return 'test' if group in TEST else 'val' if group in VAL else 'train'


def cut_reference(annotation,start,end):
    result=[];cursor=0.;duration=end-start
    for item in annotation:
        left=max(start,float(item['time']));right=min(end,float(item['time']+item['duration']))
        if right<=left:continue
        a,b=left-start,right-start
        if a>cursor+.002:result.append(dict(start=cursor,end=a,label='X'))
        elif a<cursor-.002:raise ValueError('Overlapping source chord annotations')
        if abs(a-cursor)<=.002:a=cursor
        result.append(dict(start=a,end=b,label=item['value']));cursor=b
    if cursor<duration:result.append(dict(start=cursor,end=duration,label='X'))
    validate_intervals(result,duration)
    return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--base-only',action='store_true',
                        help='Prepare pickup domains while the real-microphone archive downloads')
    args=parser.parse_args()
    original=ROOT/'datasets/robustness/guitarset/original'
    OUTPUT.mkdir(parents=True,exist_ok=True)
    manifest=OUTPUT/('base-manifest.jsonl' if args.base_only else 'manifest.jsonl')
    if manifest.exists():raise ValueError('Refusing to overwrite frozen large-data protocol')
    paths=sorted(original.rglob('*_comp.jams'))
    if len(paths)!=180:raise ValueError('Expected 180 comp performances')
    protocol=dict(version=1, dataset='GuitarSet 1.1.0',source='https://zenodo.org/records/3371780',
        known_annotation_issues='https://github.com/marl/GuitarSet/issues/5',
        excluded_recordings=sorted(EXCLUDED),test_groups=sorted(TEST),val_groups=sorted(VAL),
        group_policy='composition-disjoint; all players, tempi, segments, microphones and effects grouped',
        max_segment_seconds=24,overlap_seconds=0,seeds=SEEDS,
        methods=['C1','C2'],epochs=12,steps_per_epoch=100,
        initialization='fresh original ChordFormer fold0 per run, NOT previous adapted weights',
        selection='minimum validation six-head CE including epoch0; no test-score selection',
        train_conditions=['clean','overdrive','room_noise','microphone'],
        test_conditions=['clean','overdrive','room_noise','microphone','unseen_hardclip'],
        live_audit_use='diagnostic only; previously inspected, not a new blind accuracy set',
        upstream_pretraining_overlap='unknown',performers_held_out=False)
    (OUTPUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[];unique_seconds=Counter();recording_counts=Counter();segments=Counter()
    for path in paths:
        if path.stem in EXCLUDED:continue
        group=path.stem.split('_')[1].split('-')[0];partition=split(group)
        mix=next(original.rglob(path.stem+'_mix.wav'))
        x,sr=sf.read(mix,dtype='float32',always_2d=True)
        if not args.base_only:
            mic=next(original.rglob(path.stem+'_mic.wav'))
            microphone,mic_sr=sf.read(mic,dtype='float32',always_2d=True)
            if sr!=mic_sr or x.shape!=microphone.shape:raise ValueError('Unaligned microphone view: '+path.stem)
        annotations=json.loads(path.read_text())['annotations']
        performed=[a for a in annotations if a['namespace']=='chord' and
            'separate string' in a['annotation_metadata'].get('annotation_rules','')]
        if len(performed)!=1:raise ValueError('Ambiguous performed chord reference')
        clean_sha=hashlib.sha256(mix.read_bytes()).hexdigest()
        edges=np.linspace(0,len(x),int(np.ceil(len(x)/sr/24))+1,dtype=int)
        recording_counts[partition]+=1;unique_seconds[partition]+=len(x)/sr
        for index,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
            identifier=path.stem+f'--part{index:02d}'
            reference=cut_reference(performed[0]['data'],left/sr,right/sr)
            conditions=protocol['test_conditions'] if partition=='test' else protocol['train_conditions']
            for condition in conditions:
                if args.base_only and condition=='microphone':continue
                seed=20261128+int(hashlib.sha256(identifier.encode()).hexdigest()[:7],16)
                if condition=='microphone':
                    signal,effects=apply(microphone[left:right],sr,'clean',seed)
                    effects.update(condition='microphone',synthetic=False,domain='real paired microphone',
                        source_sha256=hashlib.sha256(mic.read_bytes()).hexdigest())
                else:signal,effects=apply(x[left:right],sr,condition,seed)
                name=identifier+'--'+condition+'.wav';sf.write(OUTPUT/name,signal,sr,subtype='PCM_16')
                rows.append(dict(recording_id=identifier,performance_id=path.stem,group_id=group,
                    split=partition,condition=condition,audio=name,reference=reference,
                    duration=(right-left)/sr,source_offset_seconds=left/sr,
                    clean_sha256=clean_sha,seed=seed,effects=effects,
                    style=group.rstrip('123'),source=protocol['source'],license='CC BY 4.0',
                    reference_type='dataset_performed_chords_semiautomatic_with_manual_verification',
                    pretraining_overlap='unknown'))
            segments[partition]+=1
        print(path.stem,partition,len(rows),'views',flush=True)
    validate_splits(rows)
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    summary=dict(recordings=dict(recording_counts),unique_performance_seconds=dict(unique_seconds),
        unique_segments=dict(segments),condition_views=dict(Counter(r['split'] for r in rows)),
        condition_seconds={s:sum(r['duration'] for r in rows if r['split']==s) for s in ('train','val','test')},
        total_rows=len(rows),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((OUTPUT/'protocol.json').read_bytes()).hexdigest(),
        augmented_views_are_not_independent_performances=True)
    (OUTPUT/('base-summary.json' if args.base_only else 'summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
