"""Held-out real JAAH feature tests; missing extension labels are NOT negatives."""
from collections import Counter,defaultdict
import json
import numpy as np
import torch
from training.robustness.jazz_annotations import OUT
from training.robustness.jazz_features import DATA
from training.robustness.jazz_model import JazzRoot,JazzExtensions,EXT_SIZES
from training.robustness.jazz_train import MODELS
from training.robustness.next_data import save,sha

HEADS=['seventh','ninth','eleventh','sixth_thirteenth']


def counts(root_pred,quality_pred,pred,root,quality,closed,partial,weights):
    c=Counter();w=np.asarray(weights,dtype=np.float64)
    c['seconds']=float(w.sum());c['root_correct_seconds']=float(w[root_pred==root].sum())
    q=quality>=0;c['quality_seconds']=float(w[q].sum());c['quality_correct_seconds']=float(w[q&(quality_pred==quality)].sum())
    complete=(closed>=0).all(1)&q
    exact=complete&(root_pred==root)&(quality_pred==quality)&(pred==closed).all(1)
    c['closed_symbol_seconds']=float(w[complete].sum());c['closed_symbol_match_seconds']=float(w[exact].sum())
    for k,name in enumerate(HEADS):
        positive=partial[:,k]>0;negative=partial[:,k]==0;unknown=(partial[:,k]<0)&(root>0)
        correct=pred[:,k]==partial[:,k]
        for suffix,mask in [('positive',positive),('correct_positive',positive&correct),
            ('root_and_correct_positive',positive&correct&(root_pred==root)),
            ('positive_omission',positive&(pred[:,k]==0)),('N_negative',negative),
            ('N_false_extension',negative&(pred[:,k]>0)),('unwritten',unknown),
            ('unwritten_proposal',unknown&(pred[:,k]>0))]:c[name+'_'+suffix+'_seconds']=float(w[mask].sum())
    return c


def rates(c):
    result=dict(c)
    def ratio(a,b):return c[a]/c[b] if c[b] else None
    result.update(root_accuracy=ratio('root_correct_seconds','seconds'),quality_accuracy=ratio('quality_correct_seconds','quality_seconds'),
        parsed_symbol_match=ratio('closed_symbol_match_seconds','closed_symbol_seconds'))
    for name in HEADS:
        for field,num,den in [('explicit_type_recall','correct_positive','positive'),
            ('root_joint_recall','root_and_correct_positive','positive'),('explicit_omission_rate','positive_omission','positive'),
            ('N_false_extension_rate','N_false_extension','N_negative'),('unwritten_proposal_rate','unwritten_proposal','unwritten')]:
            result[name+'_'+field]=ratio(name+'_'+num+'_seconds',name+'_'+den+'_seconds')
    return result


def main():
    torch.set_num_threads(4);complete=json.loads((MODELS/'complete.json').read_text(encoding='utf-8'))
    if sha(OUT/'training-protocol.json')!=complete['protocol_sha256']:raise ValueError('Frozen protocol changed')
    manifest=DATA/'manifest.json';protocol=json.loads((OUT/'training-protocol.json').read_text(encoding='utf-8'))
    if sha(manifest)!=protocol['manifest_sha256']:raise ValueError('Sealed feature data changed')
    rows=[r for r in json.loads(manifest.read_text(encoding='utf-8')) if r['split']=='test']
    data=[]
    for row in rows:
        path=DATA/row['cache']
        if sha(path)!=row['cache_sha256']:raise ValueError('Held-out features changed')
        with np.load(path) as z:
            known=z['root']>=0;data.append((row,{k:z[k][known].copy() for k in z.files}))
    roots={};reports=[]
    for entry in complete['roots']:
        path=MODELS/entry['checkpoint']
        if sha(path)!=entry['sha256']:raise ValueError('Root checkpoint changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        model=JazzRoot().cuda().eval();model.load_state_dict(state['state']);roots[entry['seed']]=model
    for run in complete['runs']:
        path=MODELS/run['checkpoint']
        if sha(path)!=run['sha256']:raise ValueError('Extension checkpoint changed')
        state=torch.load(path,map_location='cuda',weights_only=True)
        root_entry=next(r for r in complete['roots'] if r['seed']==run['seed'])
        if state['root_checkpoint_sha256']!=root_entry['sha256']:raise ValueError('Wrong estimated-root model')
        model=JazzExtensions(run['method']=='partial_root').cuda().eval();model.load_state_dict(state['state']);total=Counter();per_record=[]
        with torch.no_grad():
            for row,item in data:
                pp=[];rp=[];qp=[]
                for start in range(0,len(item['x']),4096):
                    x=torch.as_tensor(item['x'][start:start+4096],device='cuda')
                    h,r,q=roots[run['seed']](x);ext=model(x,h,r)
                    pp.append(torch.stack([p.argmax(-1) for p in ext.split(EXT_SIZES,-1)],-1).cpu().numpy())
                    rp.append(r.argmax(-1).cpu().numpy());qp.append(q.argmax(-1).cpu().numpy())
                c=counts(np.concatenate(rp),np.concatenate(qp),np.concatenate(pp),item['root'],item['quality'],
                    item['closed'],item['partial'],item['weights']);total.update(c)
                per_record.append(dict(id=row['id'],tune=row['tune'],scores=rates(c)))
        reports.append(dict(method=run['method'],seed=run['seed'],scores=rates(total),per_record=per_record))
        print('Held-out jazz features',run['method'],run['seed'],flush=True)
    grouped=defaultdict(list)
    for run in reports:grouped[run['method']].append(run['scores'])
    summary={}
    metrics=['root_accuracy','quality_accuracy','parsed_symbol_match']+[h+'_'+m for h in HEADS for m in
        ['explicit_type_recall','root_joint_recall','explicit_omission_rate','N_false_extension_rate','unwritten_proposal_rate']]
    for method,items in grouped.items():
        summary[method]={}
        for metric in metrics:
            values=[r[metric] for r in items if r[metric] is not None]
            summary[method][metric]=dict(mean=float(np.mean(values)),std=float(np.std(values)),minimum=min(values),maximum=max(values)) if values else None
    save(OUT/'feature-test.json',dict(summary=summary,runs=reports,recordings=len(rows),tune_groups=len({r['tune'] for r in rows}),
        selected_weights_sha256=sha(MODELS/'complete.json'),test_used_for_selection=False,
        reference='JAAH provided symbols; unpublished extensions are unknown, not verified absent',
        not_a_ChordFormer_evaluation=True,production_model_changed=False,
        limitations=['NNLS feature model, not end-to-end audio','no verified harmonic extension-absence negatives',
            'unwritten proposal rate is NOT false-positive rate','parsed symbol match is NOT physical chord-tone accuracy',
            'no upstream pretraining independence claim for the production model']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
