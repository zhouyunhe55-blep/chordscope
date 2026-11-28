"""Actual training for learned spectral remix and learned-tone frequency models."""
import argparse
from collections import defaultdict
import copy
from functools import lru_cache
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .native import Native,ROOT
from .models import supervised
from .next_models import (SCHEMA,SpectralRemixer,LearnedToneEncoder,
    ToneFrequencyAdapter,contrastive_tone_loss,native_db)
from .next_data import OUT,save,sha,mel


def seed():
    random.seed(20261129);np.random.seed(20261129);torch.manual_seed(20261129)
    torch.cuda.manual_seed_all(20261129);torch.set_num_threads(4)


def tone():
    seed();directory=OUT/'tone-data';rows=json.loads((directory/'manifest.json').read_text())
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    if {r['content'] for r in train}&{r['content'] for r in rows if r['split']!='train'}:
        raise ValueError('Tone content leakage')
    presets=sorted({r['preset'] for r in train});classes={p:i for i,p in enumerate(presets)}
    grouped=defaultdict(list)
    for row in train:grouped[row['preset']].append(row)
    data={r['name']:np.load(directory/r['feature']) for r in train+val}
    encoder=LearnedToneEncoder().cuda();classifier=torch.nn.Linear(64,len(presets)).cuda()
    optimizer=torch.optim.AdamW(list(encoder.parameters())+list(classifier.parameters()),lr=5e-4)
    def crop(row,randomize):
        x=data[row['name']];start=random.randrange(max(1,x.shape[1]-128+1)) if randomize else 0
        x=x[:,start:start+128]
        return np.pad(x,((0,0),(0,max(0,128-x.shape[1]))),constant_values=-80)
    def validate():
        encoder.eval();classifier.eval()
        with torch.no_grad():
            x=torch.as_tensor(np.stack([crop(r,False) for r in val]),device='cuda')
            embeddings=encoder(x)
            y=torch.tensor([classes[r['preset']] for r in val],device='cuda')
            contents=torch.tensor([r['content'] for r in val],device='cuda')
            loss=contrastive_tone_loss(embeddings,y,contents)+F.cross_entropy(classifier(embeddings),y)
            return float(loss)
    best=validate();best_state=copy.deepcopy(encoder.state_dict());history=[dict(step=0,validation_loss=best)]
    for step in range(1,401):
        encoder.train();classifier.train()
        batch=[r for preset in presets for r in random.sample(grouped[preset],2)]
        x=torch.as_tensor(np.stack([crop(r,True) for r in batch]),device='cuda')
        y=torch.tensor([classes[r['preset']] for r in batch],device='cuda')
        contents=torch.tensor([r['content'] for r in batch],device='cuda')
        embedding=encoder(x)
        loss=contrastive_tone_loss(embedding,y,contents)+F.cross_entropy(classifier(embedding),y)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(encoder.parameters(),2.);optimizer.step()
        if step%40==0:
            score=validate();history.append(dict(step=step,training_loss=float(loss.detach()),validation_loss=score))
            if score<best:best,best_state=score,copy.deepcopy(encoder.state_dict())
            print('Tone encoder',history[-1],flush=True)
    path=OUT/'models/tone-encoder.pt';path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state=best_state,schema=SCHEMA,source='EGDB-PG six-preset subset',
        manifest_sha256=sha(directory/'manifest.json'),selection='validation contrastive + classification loss',
        official_Ti_hFT=False),path)
    save(OUT/'tone-training.json',dict(history=history,presets=presets,steps=400,seed=20261129,
        test_used=False,selected_weight_sha256=sha(path),train_contents=sorted({r['content'] for r in train})))


def embed_tone(encoder,array):
    chunks=[]
    with torch.no_grad():
        for left in range(0,array.shape[1],128):
            part=array[:,left:left+128]
            if part.shape[1]<32 and chunks:continue
            part=np.pad(part,((0,0),(0,max(0,128-part.shape[1]))),constant_values=-80)
            chunks.append(encoder(torch.as_tensor(part,device='cuda')[None])[0])
    return F.normalize(torch.stack(chunks).mean(0),dim=0)


def frequency_data():
    import soundfile as sf
    directory=OUT/'frequency-data';directory.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(s) for s in (ROOT/'runs/robustness/large-cache-v1/manifest.jsonl').read_text().splitlines()]
    state=torch.load(OUT/'models/tone-encoder.pt',weights_only=True,map_location='cuda')
    encoder=LearnedToneEncoder().cuda().eval();encoder.load_state_dict(state['state'])
    encoder_hash=sha(OUT/'models/tone-encoder.pt');results=[]
    for i,row in enumerate(rows):
        path=directory/(row['recording_id']+'--'+row['condition']+'--'+encoder_hash[:12]+'.npy')
        if not path.exists():
            x,sr=sf.read(ROOT/'runs/robustness/large-data-v1'/row['audio'],dtype='float32')
            embedding=embed_tone(encoder,mel(x,sr));np.save(path,embedding.cpu().numpy())
        results.append(dict(row,tone=path.name,tone_encoder_sha256=encoder_hash))
        if (i+1)%100==0:print('Frequency tone embeddings',i+1,'/',len(rows),flush=True)
    save(directory/'manifest.json',results)


def train_adapters(route):
    seed();native=Native(0);native.net.eval()
    directory=OUT/('remix-data' if route=='remix' else 'frequency-data')
    manifest=directory/'manifest.json';rows=json.loads(manifest.read_text())
    if route=='remix' and len(rows)!=356:raise ValueError('Incomplete remix cache')
    if route=='frequency' and len(rows)!=1372:raise ValueError('Incomplete tone cache')
    candidates=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='val']
    @lru_cache(maxsize=16)
    def load(name):
        row=next(r for r in rows if r['cache']==name)
        if row['split']=='test':raise ValueError('Training attempted to load test targets')
        path=directory/name if route=='remix' else ROOT/'runs/robustness/large-cache-v1'/name
        with np.load(path) as z:
            if route=='remix':return torch.from_numpy(z['spectrum'].copy()),torch.from_numpy(z['targets'].copy())
            return torch.from_numpy(z['cqt'].copy()),torch.from_numpy(z['targets'].copy())
    methods=['remix'] if route=='remix' else ['frequency_plain','frequency_tone']
    for method in methods:
        seed();model=(SpectralRemixer() if route=='remix' else ToneFrequencyAdapter(method=='frequency_tone')).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01)
        def features(row):
            x,target=load(row['cache']);x=x.cuda();target=target.cuda()
            if route=='remix':return model(x)[0],target
            embedding=torch.as_tensor(np.load(directory/row['tone']),device='cuda')
            return model(x,embedding),target
        def validate():
            model.eval();losses=[]
            with torch.no_grad():
                for row in validation:
                    x,y=features(row);right=min(320,len(x))
                    logits=torch.cat(native.net(x[None,:right]),-1)
                    losses.append(float(supervised(logits,y[:right])))
            return float(np.mean(losses))
        best=validate();history=[dict(epoch=0,validation_loss=best)]
        best_state=copy.deepcopy(model.state_dict());best_epoch=0;started=time.monotonic()
        for epoch in range(1,9):
            model.train();losses=[]
            for step in range(80):
                row=random.choice(candidates);x,y=features(row)
                start=random.randrange(max(1,len(x)-192+1));end=min(len(x),start+192)
                left=max(0,start-64);right=min(len(x),end+64)
                logits=torch.cat(native.net(x[None,left:right]),-1)[start-left:end-left]
                loss=supervised(logits,y[start:end])
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();losses.append(float(loss.detach()))
            value=validate()
            if value<best:best,best_state,best_epoch=value,copy.deepcopy(model.state_dict()),epoch
            history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_loss=value))
            print(method,history[-1],flush=True)
        if any(p.grad is not None for p in native.net.parameters()):raise ValueError('Frozen recognizer acquired parameter gradients')
        path=OUT/'models'/(method+'.pt');path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(state=best_state,method=method,schema=SCHEMA,encoder_sha256=native.sha256,
            manifest_sha256=sha(manifest),tone_encoder_sha256=sha(OUT/'models/tone-encoder.pt') if route!='remix' else None,
            best_epoch=best_epoch,quality='experimental_not_promoted'),path)
        save(OUT/(method+'-training.json'),dict(history=history,steps=640,best_epoch=best_epoch,
            elapsed_seconds=time.monotonic()-started,checkpoint_sha256=sha(path),test_used=False,
            frozen_recognizer_parameters_have_no_gradients=True,official_Ti_hFT=False))
        load.cache_clear();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['tone','frequency-data','remix','frequency']);a=p.parse_args()
    seed();OUT.mkdir(parents=True,exist_ok=True)
    if a.stage=='tone':tone()
    elif a.stage=='frequency-data':frequency_data()
    else:train_adapters(a.stage)
