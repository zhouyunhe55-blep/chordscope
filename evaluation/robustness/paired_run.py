"""Held-out player/amp tests only after all six validation selections finish."""
from collections import defaultdict
import json
import numpy as np
import torch
from training.robustness.native import Native,ROOT,SIZES,HOP,SR,vendor_context
from training.robustness.paired_model import PairedChordModel
from training.robustness.paired_data import OUT,DATA,MODELS
from training.robustness.next_data import save,sha
from .ceiling import reference_boundary_decode
from .soft_boundary import decode as boundary_decode
from .next_run import score_record


def model_probabilities(native,model,cqt):
    outputs=[[] for _ in range(6)];changes=[]
    with torch.no_grad():
        for start in range(0,len(cqt),1200):
            end=min(len(cqt),start+1200);left=max(0,start-100);right=min(len(cqt),end+100)
            x=cqt[left:right].cuda()
            if model is None:parts=native.net(x[None])
            else:
                result=model(x);parts=result['logits'].split(SIZES,-1)
                changes.append(result['boundary'][start-left:end-left].sigmoid().cpu().numpy())
            for index,p in enumerate(parts):outputs[index].append(p[start-left:end-left].softmax(-1).cpu().numpy())
    return [np.concatenate(o) for o in outputs],np.concatenate(changes) if changes else None


def main():
    torch.set_num_threads(4)
    complete=json.loads((MODELS/'complete.json').read_text());manifest=DATA/'manifest.json'
    if sha(manifest)!=complete['manifest_sha256']:raise ValueError('Paired data changed after selection')
    rows=[r for r in json.loads(manifest.read_text()) if r['split']=='test']
    native=Native(0);models={'C0':None}
    for run in complete['runs']:
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Selected weights changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        if state['encoder_sha256']!=native.sha256 or state['manifest_sha256']!=sha(manifest):raise ValueError('Mismatched initialization')
        model=PairedChordModel(native.net.chordfor).cuda().eval();model.load_state_dict(state['state'])
        models[run['method']+'_'+str(run['seed'])]=model
    with vendor_context():
        from extractors.xhmm_ismir import XHMMDecoder
        decoder=XHMMDecoder(template_file='data/full_chord_list.txt')
    grouped=defaultdict(list);details=[]
    for row in rows:
        path=DATA/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Held-out input changed')
        with np.load(path) as z:views=torch.from_numpy(z['cqt'].copy())
        for view,name in enumerate(['directinput','micamp','ego','exo']):
            for method,model in models.items():
                prob,boundary=model_probabilities(native,model,views[view])
                safe=[np.maximum(p,1e-8) for p in prob]
                names,obs=decoder.get_chord_tag_obs(safe)
                variants={method+'__native':decoder.decode(safe,np.ones(len(obs),dtype=int))}
                if model is not None:
                    variants[method+'__soft_boundary']=boundary_decode(obs,names,boundary)
                else:
                    edges=sorted({0.,row['duration'],*[r['start'] for r in row['reference']],*[r['end'] for r in row['reference']]})
                    variants['C0__reference_boundaries']=reference_boundary_decode(obs,names,edges,HOP/SR)
                    # Numerical parity test: no learned prior must reproduce native decoding.
                    if boundary_decode(obs,names,np.zeros(len(obs)),strength=0)!=variants[method+'__native']:
                        raise ValueError('Soft decoder differs from native at zero strength')
                for variant,labels in variants.items():
                    adapted=dict(recording_id=row['id'],performance_id=row['id'],group_id=row['quality'],
                        condition=name,reference=row['reference'],duration=row['duration'])
                    record=score_record(native,adapted,labels);record.pop('boundaries')
                    record['method']=variant
                    grouped[variant+' / '+name].append(record);details.append(record)
            print('Held-out evaluated',row['id'],name,flush=True)
    summary={}
    for key,items in grouped.items():
        summary[key]={}
        for metric in ['root','majmin','sevenths','sevenths_inv','full_structure']:
            correct=sum(r['scores'][metric]['correct_seconds'] for r in items)
            seconds=sum(r['scores'][metric]['evaluated_seconds'] for r in items)
            summary[key][metric]=dict(accuracy=correct/seconds if seconds else None,
                correct_seconds=correct,evaluated_seconds=seconds)
    save(OUT/'paired-test-v3.json',dict(summary=summary,details=details,
        test_player='P2',test_file_groups=len(rows),paired_views=4,
        selected_weights_sha256=sha(MODELS/'complete.json'),production_model_changed=False,
        reference_type='source-MIDI-derived complete sustained chord cores; unknown sections excluded',
        limitations=['not manually verified concert harmony','five exercise files of one held-out player/amp',
            'unknown upstream pretraining overlap','not high-gain distortion or full-band mixture proof',
            'reference-boundary scores are diagnostics, not deployable scores',
            'no segmentation F1 from X-gapped references is claimed']))


if __name__=='__main__':main()
