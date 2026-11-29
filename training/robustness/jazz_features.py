"""Real JAAH released NNLS features; never reconstruct audio or fake CQT."""
import gzip
import json
import numpy as np
from scipy.ndimage import uniform_filter1d
from .jazz_annotations import SOURCE,OUT,jaah_rows,targets
from .next_data import save,sha

DATA=OUT/'features'


def contextual_features(chroma,step):
    if chroma.ndim!=2 or chroma.shape[1]!=12 or not np.isfinite(chroma).all() or (chroma<0).any():
        raise ValueError('Expected nonnegative finite12-bin NNLS chroma')
    energy=chroma.sum(1);x=np.sqrt(chroma/np.maximum(energy[:,None],1e-8))
    short=uniform_filter1d(x,size=max(1,round(.35/step)),axis=0,mode='nearest')
    long=uniform_filter1d(x,size=max(1,round(1.2/step)),axis=0,mode='nearest')
    variance=uniform_filter1d(x*x,size=max(1,round(1.2/step)),axis=0,mode='nearest')-long*long
    return np.concatenate([x,short,long,np.sqrt(np.maximum(variance,0)),np.log1p(energy)[:,None]],1).astype(np.float32)


def main():
    DATA.mkdir(parents=True,exist_ok=True);rows=[];excluded=[]
    mapping=json.loads((SOURCE/'jaah/features/db.json').read_text(encoding='utf-8-sig'))
    database={r['uid']:r['nnls_chroma']['path'] for r in mapping}
    protocol=dict(source='JAAH author-released NNLS chroma, not downloaded/reconstructed audio',
        feature_schema='four12-bin context profiles + log-energy49',context_seconds=[.35,1.2],
        chroma_order='unchanged author column order; root classifier learns association, no unverified C/A relabeling',
        chord_boundary_exclusion_seconds=.15,split='normalized-title hash from annotation audit, not adjusted for scores',
        unknown_extensions='unwritten is unknown; 11/13 shorthand does not establish all lower tones as audible',
        known_extension_negatives='annotated N only; no verified absence negatives inside harmonic music',
        purpose='feature-only diagnostic; NOT ChordFormer fine-tuning or a production jazz engine',
        source_annotation_audit_sha256=sha(OUT/'annotation-audit.json'),production_model_changed=False)
    pp=OUT/'feature-protocol.json'
    if pp.exists() and json.loads(pp.read_text(encoding='utf-8-sig'))!=protocol:raise ValueError('Jazz feature protocol changed')
    save(pp,protocol)
    for row in jaah_rows():
        path=SOURCE/'jaah/features'/(row['id']+'.csv.gz')
        if database.get(row['mbid'])!=path.name:
            excluded.append(dict(id=row['id'],reason='author MBID-to-feature table does not confirm this file'));continue
        with gzip.open(path,'rt') as f:a=np.loadtxt(f,delimiter=',',dtype=np.float64)
        times=a[:,0];step=float(np.median(np.diff(times)))
        if a.shape[1]!=13 or not (np.diff(times)>0).all():raise ValueError('Malformed released feature times')
        if abs(step-2048/44100)>.00001:raise ValueError('Unexpected feature frame rate')
        difference=abs(float(times[-1]+step)-row['duration'])
        if difference>max(3.,row['duration']*.02):
            excluded.append(dict(id=row['id'],reason='feature duration and recording metadata mismatch',difference_seconds=difference));continue
        features=contextual_features(a[:,1:],step);n=len(times)
        root=np.full(n,-100,np.int64);quality=np.full(n,-100,np.int64)
        closed=np.full((n,4),-100,np.int64);partial=closed.copy();weights=np.maximum(0,np.minimum(step,row['duration']-times)).astype(np.float32)
        for event in row['intervals']:
            use=(times>=event['start']+.15)&(times<event['end']-.15)&(weights>0);t=targets(event['label'])
            root[use]=t['root'];quality[use]=t['quality'];closed[use]=t['strict'][2:];partial[use]=t['partial'][2:]
        cache=DATA/(row['id']+'.npz')
        np.savez_compressed(cache,x=features,root=root,quality=quality,closed=closed,partial=partial,weights=weights)
        result={k:v for k,v in row.items() if k not in ['intervals','features']}
        result.update(cache=cache.name,cache_sha256=sha(cache),source_feature_sha256=sha(path),frames=n,
            labeled_seconds=float(weights[root>=0].sum()),duration_difference_seconds=difference,
            explicit_positive_seconds={name:float(weights[partial[:,k]>0].sum()) for k,name in enumerate(['seventh','ninth','eleventh','sixth_thirteenth'])},
            known_N_negative_seconds=float(weights[root==0].sum()))
        rows.append(result)
    if not rows:raise ValueError('No valid real jazz features')
    groups={}
    for r in rows:
        if r['tune'] in groups and groups[r['tune']]!=r['split']:raise ValueError('Tune leakage')
        groups[r['tune']]=r['split']
    save(DATA/'manifest.json',rows)
    summary=dict(recordings=len(rows),tune_groups=len(groups),excluded=excluded,
        per_split={s:dict(recordings=sum(r['split']==s for r in rows),tunes=len({r['tune'] for r in rows if r['split']==s}),
            labeled_seconds=sum(r['labeled_seconds'] for r in rows if r['split']==s),
            positive_seconds={name:sum(r['explicit_positive_seconds'][name] for r in rows if r['split']==s) for name in ['seventh','ninth','eleventh','sixth_thirteenth']}) for s in ['train','val','test']},
        manifest_sha256=sha(DATA/'manifest.json'),real_author_extracted_jazz_features=True,raw_audio_available=False,
        negative_harmonic_examples_verified=False,not_a_ChordFormer_checkpoint=True)
    save(OUT/'feature-summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
