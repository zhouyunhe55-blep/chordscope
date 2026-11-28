"""Lightweight tone-proxy conditioning of the final native encoder layer.

This is an original experimental adapter, not a Ti-hFT implementation or a
claim that CQT energy statistics disentangle timbre from musical content.
"""
import copy
import torch
from torch import nn

TONE_SCHEMA = 'native-prefix3-cqt18-tone16-v1'


def tone_statistics(cqt):
    if cqt.ndim != 3 or cqt.shape[-1] != 252:
        raise ValueError('Expected [batch, frames, 252] native CQT')
    bands = cqt.reshape(cqt.shape[0], cqt.shape[1], 7, 36)/80
    mean = bands.mean((1, 3))
    std = bands.std((1, 3), unbiased=False)
    frame_energy = bands.mean((2, 3))
    return torch.cat([mean, std, frame_energy.mean(1, keepdim=True),
                      frame_energy.std(1, keepdim=True, unbiased=False)], -1)


class ToneAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.modulation = nn.Linear(32, 512)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, prefix, statistics):
        scale, shift = self.modulation(self.encoder(statistics)).chunk(2, -1)
        return prefix*(1+.1*scale.tanh()[:, None])+ .1*shift.tanh()[:, None]


class ToneModel(nn.Module):
    def __init__(self, last_block, output_head, method='C2'):
        super().__init__()
        if method not in ('C0', 'C1', 'C2', 'C3'):
            raise ValueError('Unknown tone ablation')
        self.method = method
        self.last_block = copy.deepcopy(last_block)
        self.output_head = copy.deepcopy(output_head)
        self.adapter = ToneAdapter().to(next(output_head.parameters()).device)
        self.last_block.requires_grad_(method in ('C1', 'C2'))
        self.output_head.requires_grad_(method in ('C1', 'C2'))
        self.adapter.requires_grad_(method in ('C2', 'C3'))

    def forward(self, prefix, statistics):
        if self.method in ('C2', 'C3'):
            prefix = self.adapter(prefix, statistics)
        if self.method in ('C0', 'C3'):
            self.last_block.eval()
        output = self.last_block(prefix.transpose(0, 1), None).transpose(0, 1)
        return self.output_head(output)
