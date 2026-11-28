"""Small trainable heads and component gates above a frozen ChordFormer."""
import torch
from torch import nn
from torch.nn import functional as F
from .native import SIZES, IGNORE


def supervised(logits, targets):
    losses = []
    for k, part in enumerate(logits.split(SIZES, dim=-1)):
        use = targets[:, k] != IGNORE
        if use.any():
            losses.append(F.cross_entropy(part[use], targets[use, k]))
    return torch.stack(losses).mean() if losses else logits.sum()*0


def consistency(clean_logits, changed_logits, targets, boundary_mask, teacher_logits):
    losses = []
    for k, (clean, changed, teacher) in enumerate(zip(
            clean_logits.split(SIZES, -1), changed_logits.split(SIZES, -1),
            teacher_logits.split(SIZES, -1))):
        use = boundary_mask & (targets[:, k] != IGNORE) & (teacher.argmax(-1) == targets[:, k])
        if use.any():
            # Clean student is detached; the native teacher only gates trusted frames.
            losses.append(F.kl_div(changed[use].log_softmax(-1),
                                    clean[use].detach().softmax(-1), reduction='batchmean'))
    return torch.stack(losses).mean() if losses else changed_logits.sum()*0


class ComponentGate(nn.Module):
    def __init__(self, views=3, shared=False):
        super().__init__()
        self.views, self.shared = views, shared
        outputs = views if shared else views*6
        self.network = nn.Sequential(nn.Linear(views*19, 48), nn.SiLU(), nn.Linear(48, outputs))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, logits, available):
        # logits: [frames, views, 100]; missing views always get exactly zero weight.
        if logits.ndim != 3 or logits.shape[1:] != (self.views, sum(SIZES)):
            raise ValueError('Incorrect native head layout')
        if available.shape != logits.shape[:2] or not available.any(-1).all():
            raise ValueError('Each frame needs at least one available input')
        parts = [part.softmax(-1) for part in logits.split(SIZES, dim=-1)]
        stats = []
        for part in parts:
            mean = (part*available[..., None]).sum(1)/available.sum(1, keepdim=True)
            entropy = -(part*part.clamp_min(1e-8).log()).sum(-1)/torch.log(
                torch.tensor(part.shape[-1], device=part.device))
            stats.extend([entropy, part.max(-1).values,
                          (part-mean[:, None]).abs().mean(-1)])
        features = torch.cat(stats+[available.float()], -1)
        scores = self.network(features)
        scores = scores[:, None, :].expand(-1, 6, -1) if self.shared else scores.reshape(-1, 6, self.views)
        weights = scores.masked_fill(~available[:, None, :], -torch.inf).softmax(-1)
        probabilities = [(part*weights[:, k, :, None]).sum(1) for k, part in enumerate(parts)]
        return probabilities, weights


def probability_loss(probabilities, targets):
    losses = []
    for k, part in enumerate(probabilities):
        use = targets[:, k] != IGNORE
        if use.any():
            losses.append(F.nll_loss(part[use].clamp_min(1e-8).log(), targets[use, k]))
    return torch.stack(losses).mean() if losses else probabilities[0].sum()*0
