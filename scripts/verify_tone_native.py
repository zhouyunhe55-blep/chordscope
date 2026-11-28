"""Check zero-modulation equivalence and real native-layer gradient behavior."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.robustness.native import Native, CQT_CROP_START
from training.robustness.tone import ToneModel, tone_statistics

native = Native(0)
cqt = np.random.default_rng(28).uniform(-80, 0, (192, 252)).astype(np.float32)
prefix = torch.as_tensor(native.prefix(cqt), device='cuda')[None]
statistics = tone_statistics(torch.as_tensor(cqt, device='cuda')[None])
with torch.no_grad():
    expected = torch.cat(native.net(torch.as_tensor(cqt, device='cuda')[None]), -1)
errors = {}
for method in ('C0', 'C2', 'C3'):
    model = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, method).cuda().eval()
    with torch.no_grad():
        error = float((model(prefix, statistics)[0]-expected).abs().max())
    if error > 2e-5:
        raise RuntimeError('Initial native equivalence failed: '+str(error))
    errors[method] = error
model = ToneModel(native.net.chordfor.conformer_layers[-1], native.head, 'C2').cuda().train()
model(prefix, statistics).square().mean().backward()
assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.last_block.parameters())
assert model.adapter.modulation.weight.grad is not None
assert all(p.grad is None for p in native.net.parameters())
print(json.dumps(dict(initial_maximum_logit_errors=errors,
                      last_block_gradient=True, frozen_native_unchanged=True)))
