#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/chordscope
source /root/miniconda3/etc/profile.d/conda.sh
conda activate moss-music
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$ROOT/cache/huggingface"
export XDG_CACHE_HOME="$ROOT/cache"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
python - "$ROOT" <<'CHECK'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
report=root/"reports/model-verification.json"
if not report.is_file() or not json.loads(report.read_text()).get("valid"):
    raise SystemExit("Run scripts/verify-model.py successfully before starting MOSS")
CHECK
cd "$ROOT/MOSS-Music"
exec sglang serve --model-path "$ROOT/models/MOSS-Music-8B-Instruct" \
  --trust-remote-code --host 127.0.0.1 --port 30000 \
  --dtype bfloat16 --context-length 4096 --max-running-requests 1 \
  --mem-fraction-static 0.80 --max-total-tokens 8192 --disable-radix-cache --attention-backend triton --sampling-backend pytorch --disable-cuda-graph
