"""Train C1/C2/C3 on paired native prefixes, keeping test labels out of selection."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from .models import supervised, consistency
from .native import Native, SIZES
from .prepare import validate_splits
from .tone import ToneModel, tone_statistics, TONE_SCHEMA


def load(manifest, splits=None):
    rows = [json.loads(s) for s in manifest.read_text(encoding='utf-8').splitlines() if s]
    validate_splits(rows)
    if splits is not None:
        rows = [r for r in rows if r['split'] in splits]
    data = {}
    for row in rows:
        if row['feature_schema'] != TONE_SCHEMA:
            raise ValueError('Unknown prefix cache schema')
        p = (manifest.parent/row['cache']).resolve()
        if not p.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Cache path escapes root')
        with np.load(p, allow_pickle=False) as z:
            item = {k: torch.from_numpy(z[k].copy()) for k in ('prefix', 'cqt', 'targets', 'mask')}
        n = len(item['prefix'])
        if item['prefix'].shape != (n, 256) or item['cqt'].shape != (n, 252) or item['targets'].shape != (n, 6):
            raise ValueError('Invalid prefix dimensions')
        if not torch.isfinite(item['prefix']).all() or not torch.isfinite(item['cqt']).all():
            raise ValueError('Non-finite prefix')
        key = row['recording_id'], row['condition']
        if key in data:
            raise ValueError('Duplicate recording/condition')
        data[key] = item
    return rows, data


def forward(model, item, left=0, right=None):
    prefix = item['prefix'][left:right].cuda()[None]
    cqt = item['cqt'][left:right].cuda()[None]
    return model(prefix, tone_statistics(cqt))[0]


def validation(model, rows, data):
    outputs, targets = [], []
    model.eval()
    with torch.no_grad():
        for row in rows:
            if row['split'] != 'val':
                continue
            item = data[(row['recording_id'], row['condition'])]
            outputs.append(forward(model, item))
            targets.append(item['targets'].cuda())
        return float(supervised(torch.cat(outputs), torch.cat(targets)))


def train(manifest, output, method, epochs=6, steps=30, seed=20261128, *, loaded=None, native=None):
    a=SimpleNamespace(manifest=Path(manifest),output=Path(output),method=method,
                      epochs=epochs,steps=steps,seed=seed)
    if a.epochs < 1 or a.steps < 1 or method not in ('C1','C2','C3'):
        raise ValueError('Valid method and positive epochs and steps required')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed); torch.set_num_threads(4)
    rows, data = loaded if loaded is not None else load(a.manifest, {'train','val'})
    if any(r['split']=='test' for r in rows):
        raise ValueError('Training loader must not receive test rows')
    native = native if native is not None else Native(0)
    if any(r['encoder_sha256'] != native.sha256 for r in rows):
        raise ValueError('Prefix cache encoder mismatch')
    model = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, a.method).cuda()
    teacher = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, 'C0').cuda().eval()
    candidates = [r for r in rows if r['split'] == 'train' and r['condition'] not in ('clean', 'unseen_hardclip')]
    if not candidates:
        raise ValueError('No paired training data')
    optimizer = torch.optim.AdamW([{'params': [p for p in model.last_block.parameters() if p.requires_grad]},
        {'params': [p for p in model.output_head.parameters() if p.requires_grad]},
        {'params': [p for p in model.adapter.parameters() if p.requires_grad], 'lr': 3e-4}], lr=3e-5, weight_decay=.01)
    best = validation(model, rows, data)
    history = [dict(epoch=0, validation_loss=best)]
    best_state, best_epoch = copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, a.epochs+1):
        model.train()
        values = []
        for step in range(a.steps):
            row = random.choice(candidates)
            changed = data[row['recording_id'], row['condition']]
            clean = data[row['recording_id'], 'clean']
            if not torch.equal(changed['targets'], clean['targets']):
                raise ValueError('Paired reference grids differ')
            n = len(clean['prefix'])
            start = random.randrange(max(1, n-192+1))
            end = min(n, start+192)
            left, right = max(0, start-64), min(n, end+64)
            core = slice(start-left, end-left)
            target = clean['targets'][start:end].cuda()
            c = forward(model, clean, left, right)[core]
            d = forward(model, changed, left, right)[core]
            with torch.no_grad():
                t = forward(teacher, clean, left, right)[core]
            anchor = torch.stack([F.kl_div(x.log_softmax(-1), y.softmax(-1), reduction='batchmean')
                                  for x, y in zip(c.split(SIZES, -1), t.split(SIZES, -1))]).mean()
            loss = .5*(supervised(c, target)+supervised(d, target))+anchor
            loss = loss+.3*consistency(c, d, target, changed['mask'][start:end].cuda(), t)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite tone training loss')
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step(); values.append(float(loss.detach()))
        score = validation(model, rows, data)
        if score < best:
            best, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch
        history.append(dict(epoch=epoch, train_loss=float(np.mean(values)), validation_loss=score))
        print(a.method, json.dumps(history[-1]), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    torch.save(dict(state=best_state, method=a.method, feature_schema=TONE_SCHEMA,
        encoder_sha256=native.sha256, fold=0, best_epoch=best_epoch, manifest_sha256=fingerprint,
        status='experimental_not_promoted'), a.output/(a.method+'.pt'))
    report = dict(method=a.method, seed=a.seed, epochs=a.epochs, steps_per_epoch=a.steps,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        best_epoch=best_epoch, history=history, encoder_sha256=native.sha256,
        manifest_sha256=fingerprint, context=64, core=192, selection='validation component loss only',
        limitation='CQT summary is a tone proxy, not a disentangled tone embedding or Ti-hFT reproduction')
    (a.output/(a.method+'-training.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--method', choices=('C1', 'C2', 'C3'), required=True)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--seed', type=int, default=20261128)
    a = p.parse_args()
    train(a.manifest,a.output,a.method,a.epochs,a.steps,a.seed)


if __name__ == '__main__':
    main()
