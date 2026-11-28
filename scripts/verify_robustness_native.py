"""Compare cached encoder/head path against the native six-output inference."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.robustness.native import Native, CQT_CROP_START, probabilities

native = Native(0)
rng = np.random.default_rng(1518)
cqt = rng.uniform(-80, 0, (256, 288)).astype(np.float32)
with torch.inference_mode():
    expected = native.net.inference(torch.as_tensor(cqt, device='cuda'))
    hidden = native.hidden(cqt[:, CQT_CROP_START:CQT_CROP_START+252])
    actual = probabilities(native.head, torch.as_tensor(hidden, device='cuda'))
errors = [float(np.max(np.abs(e-a.cpu().numpy()))) for e, a in zip(expected, actual)]
if not all(e < 2e-6 for e in errors):
    raise RuntimeError('Native parity failed: '+repr(errors))
print(json.dumps(dict(check='native encoder/head parity', maximum_head_errors=errors,
                      encoder_sha256=native.sha256, cqt_crop_start=CQT_CROP_START)))
