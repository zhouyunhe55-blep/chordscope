"""GPU head-only T1/T2 training and small F1/F2/Full gates; no production writes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .models import ComponentGate, supervised, consistency, probability_loss
from .native import SIZES, FEATURE_SCHEMA
from .prepare import validate_splits


def load_rows(manifest):
    rows = [json.loads(s) for s in manifest.read_text(encoding='utf-8').splitlines() if s]
    validate_splits(rows)
    if len({(r['recording_id'], r['condition']) for r in rows}) != len(rows):
        raise ValueError('Duplicate recording/condition')
    if len({r['encoder_sha256'] for r in rows}) != 1:
        raise ValueError('Mixed encoder checkpoints')
    data = {}
    for row in rows:
        path = (manifest.parent/row['cache']).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Cache path escapes root')
        with np.load(path, allow_pickle=False) as z:
            item = {key: z[key].copy() for key in ('hidden', 'targets', 'available', 'consistency_mask')}
            identity = json.loads(str(z['identity']))
        if identity.get('schema') != 2 or identity.get('cqt_crop_start') != 18:
            raise ValueError('Invalid/obsolete feature cache; regenerate native crop 18 features')
        h, y = item['hidden'], item['targets']
        if h.ndim != 3 or h.shape[0] != 3 or h.shape[1] != len(y) or h.shape[2] != 256:
            raise ValueError('Invalid frozen feature layout')
        if y.shape != (h.shape[1], 6) or not np.isfinite(h).all():
            raise ValueError('Invalid targets/features')
        if item['available'].shape != (3,) or not item['available'][0]:
            raise ValueError('Original input must be available')
        for k, size in enumerate(SIZES):
            if not np.all((y[:, k] == -100) | ((y[:, k] >= 0) & (y[:, k] < size))):
                raise ValueError('Invalid native target class')
        data[(row['recording_id'], row['condition'])] = item
    return rows, data


def make_head(checkpoint):
    head = nn.Linear(256, sum(SIZES)).cuda()
    head.load_state_dict(checkpoint['state'], strict=True)
    return head


def pairs(rows, data, split):
    items = []
    for row in rows:
        if row['split'] != split or row['condition'] in ('clean', 'unseen_hardclip'):
            continue
        clean = data[(row['recording_id'], 'clean')]
        changed = data[(row['recording_id'], row['condition'])]
        if not np.array_equal(clean['targets'], changed['targets']):
            raise ValueError('Paired targets differ')
        items.append(dict(clean=clean['hidden'][0], changed=changed['hidden'][0],
                          targets=clean['targets'], mask=changed['consistency_mask']))
    if not items:
        raise ValueError('No paired '+split+' records')
    return {key: torch.as_tensor(np.concatenate([r[key] for r in items]), device='cuda')
            for key in items[0]}


def gate_data(rows, data, split):
    selected = [data[(r['recording_id'], r['condition'])] for r in rows
                if r['split'] == split and r['condition'] != 'unseen_hardclip']
    if not selected:
        raise ValueError('No '+split+' data')
    return dict(hidden=torch.as_tensor(np.concatenate([x['hidden'].transpose(1, 0, 2) for x in selected]), device='cuda'),
                targets=torch.as_tensor(np.concatenate([x['targets'] for x in selected]), device='cuda'),
                available=torch.as_tensor(np.concatenate([np.tile(x['available'], (len(x['targets']), 1))
                                                           for x in selected]), device='cuda'))


def validate_head(model, val):
    losses = []
    with torch.no_grad():
        for start in range(0, len(val['targets']), 2048):
            sl = slice(start, start+2048)
            losses.append(float(supervised(model(val['changed'][sl]), val['targets'][sl])))
    return float(np.mean(losses))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--method', choices=('T1', 'T2', 'F1', 'F2', 'Full'), required=True)
    p.add_argument('--head', type=Path, help='Required T2 checkpoint for Full')
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--consistency-weight', type=float, default=.3)
    p.add_argument('--clean-anchor-weight', type=float, default=0.,
                   help='Native clean teacher KL anchor applied to both T1 and T2')
    p.add_argument('--seed', type=int, default=20261128)
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or a.consistency_weight < 0 or a.clean_anchor_weight < 0:
        p.error('Invalid training settings')
    if a.method == 'Full' and not a.head:
        p.error('Full requires an explicitly selected T2 head')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed); torch.set_num_threads(4)
    rows, data = load_rows(a.manifest)
    base = torch.load(a.manifest.parent/'native-head.pt', weights_only=True, map_location='cuda')
    if any(r['encoder_sha256'] != base['encoder_sha256'] for r in rows):
        raise ValueError('Head and encoder disagree')
    head_checkpoint = torch.load(a.head, weights_only=True, map_location='cuda') if a.head else base
    if head_checkpoint['encoder_sha256'] != base['encoder_sha256']:
        raise ValueError('Head from another encoder')
    head = make_head(head_checkpoint)
    is_gate = a.method in ('F1', 'F2', 'Full')
    if is_gate:
        head.eval()
        for param in head.parameters():
            param.requires_grad_(False)
        model = ComponentGate(shared=a.method == 'F1').cuda()
        train, val = gate_data(rows, data, 'train'), gate_data(rows, data, 'val')
        with torch.no_grad():
            train['logits'] = head(train.pop('hidden'))
            val['logits'] = head(val.pop('hidden'))
    else:
        model = head
        teacher = make_head(base).eval()
        train, val = pairs(rows, data, 'train'), pairs(rows, data, 'val')
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    history = []
    model.eval()
    with torch.no_grad():
        if is_gate:
            parts = []
            for start in range(0, len(val['targets']), 2048):
                sl = slice(start, start+2048)
                probs, _ = model(val['logits'][sl], val['available'][sl])
                parts.append(float(probability_loss(probs, val['targets'][sl])))
            best = float(np.mean(parts))
        else:
            best = validate_head(model, val)
    initial_validation_loss = best
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(len(train['targets']), device='cuda')
        total = []
        for indices in order.split(a.batch_size):
            target = train['targets'][indices]
            if is_gate:
                available = train['available'][indices].clone()
                drop = torch.rand(available.shape, device='cuda') < .1
                drop[:, 0] = False
                available &= ~drop
                probs, weights = model(train['logits'][indices], available)
                loss = probability_loss(probs, target)
            else:
                clean = model(train['clean'][indices])
                changed = model(train['changed'][indices])
                loss = (supervised(clean, target)+supervised(changed, target))/2
                if a.method == 'T2' or a.clean_anchor_weight:
                    with torch.no_grad():
                        teacher_logits = teacher(train['clean'][indices])
                if a.clean_anchor_weight:
                    anchor = torch.stack([F.kl_div(student.log_softmax(-1), reference.softmax(-1),
                        reduction='batchmean') for student, reference in zip(clean.split(SIZES, -1),
                                                                             teacher_logits.split(SIZES, -1))]).mean()
                    loss = loss+a.clean_anchor_weight*anchor
                if a.method == 'T2':
                    loss = loss+a.consistency_weight*consistency(clean, changed, target,
                        train['mask'][indices], teacher_logits)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step(); total.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            if is_gate:
                values = []
                for start in range(0, len(val['targets']), 2048):
                    sl = slice(start, start+2048)
                    probs, _ = model(val['logits'][sl], val['available'][sl])
                    values.append(float(probability_loss(probs, val['targets'][sl])))
                score = float(np.mean(values))
            else:
                score = validate_head(model, val)
        if score < best:
            best, best_state = score, copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch+1, train_loss=float(np.mean(total)), validation_loss=score))
        print(a.method, json.dumps(history[-1]), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    checkpoint = dict(state=best_state, method=a.method, encoder_sha256=base['encoder_sha256'],
        feature_schema=FEATURE_SCHEMA,
        fold=base['fold'], manifest_sha256=identity, seed=a.seed, shared=a.method == 'F1',
        head_state=head.state_dict() if is_gate else best_state,
        quality_status='experimental_not_validated_for_production')
    torch.save(checkpoint, a.output/(a.method+'.pt'))
    (a.output/(a.method+'-training.json')).write_text(json.dumps(dict(history=history,
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        validation_selection='mean native component cross entropy; no test selection',
        initial_validation_loss=initial_validation_loss,
        train_groups=sorted({r['group_id'] for r in rows if r['split'] == 'train'}),
        val_groups=sorted({r['group_id'] for r in rows if r['split'] == 'val'}),
        manifest_sha256=identity, encoder_sha256=base['encoder_sha256'],
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
