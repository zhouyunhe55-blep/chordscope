#!/usr/bin/env bash
# Server-only controlled experiments. Never activates a new serving release.
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
STORE="${CHORDSCOPE_ROOT:-/root/autodl-tmp/chordscope}"
PY="${PYTHON_BIN:-/root/miniconda3/envs/moss-music/bin/python}"
FFMPEG="${FFMPEG_BIN:-/root/miniconda3/envs/moss-music/bin/ffmpeg}"
DEVICE="${DEVICE:-cuda}"
EXP="${EXPERIMENT_ROOT:-$STORE/reports/optimization-v2}"
DATA="$STORE/datasets/unified-v1"
EXPANDED="$STORE/datasets/unified-train-expanded-v1"
CACHE="$STORE/cache/chord-training"
BASELINE="${BASELINE_RUN:-$STORE/reports/full-baseline-20261108-1030}"
mkdir -p "$EXP"
exec >> "$EXP/pipeline.log" 2>&1
cd "$PROJECT"
stage=preflight
finish() {
  code=$?
  EXIT_CODE="$code" STAGE="$stage" EXP_PATH="$EXP" "$PY" - <<'PY'
from pathlib import Path
import os,json
from datetime import datetime
Path(os.environ['EXP_PATH'],'pipeline-status.json').write_text(json.dumps(dict(state='completed' if os.environ['EXIT_CODE']=='0' else 'failed',exit_code=int(os.environ['EXIT_CODE']),stage=os.environ['STAGE'],updated_at=datetime.now().isoformat(),serving_model_changed=False),indent=2))
PY
}
trap finish EXIT
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -c 'import torch,sys; print(torch.__version__,torch.cuda.is_available()); sys.exit(0 if sys.argv[1]=="cpu" or torch.cuda.is_available() else 1)' "$DEVICE"
stage=data_audit
"$PY" -m training.diagnostics --data "$DATA" --output "$EXP/data-audit.json" --verify-audio
stage=reference_evaluation
"$PY" -m training.optimize --data "$DATA" --reference-run "$BASELINE" --output "$EXP/reference-evaluation.json" --cache "$CACHE" --ffmpeg "$FFMPEG" --device "$DEVICE"
run_trial() {
  local name="$1" data="$2"; shift 2
  local out="$EXP/$name"
  local resume=()
  if [[ -f "$out/status.json" ]] && "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["state"]=="completed" else 1)' "$out/status.json"; then
    echo "Already complete: $name"
  else
    if [[ -f "$out/last.pt" ]]; then resume=(--resume); fi
    "$PY" -u -m training.optimize --data "$data" --output "$out" --cache "$CACHE" --ffmpeg "$FFMPEG" --device "$DEVICE" --epochs 50 --patience 12 --batch-size 512 --lr .001 "${resume[@]}" "$@"
  fi
  "$PY" -m training.optimize --data "$data" --reference-run "$out" --output "$EXP/$name-evaluation.json" --cache "$CACHE" --ffmpeg "$FFMPEG" --device "$DEVICE"
}
stage=balanced_baseline
run_trial balanced-baseline "$DATA" --architecture context-mlp-v1 --context 2 --sampling group-record
stage=root_relative
run_trial root-relative "$DATA" --architecture root-relative-mlp-v2 --context 5 --sampling group-record --augment-transpose --class-balance sqrt --label-smoothing .02
stage=training_data_expansion
if [[ ! -d "$EXPANDED" ]]; then "$PY" -m training.expand_data --data "$DATA" --output "$EXPANDED"; fi
"$PY" - "$DATA" "$EXPANDED" <<'PY'
from pathlib import Path
import sys,json
from training.adapters import digest
source,expanded=map(Path,sys.argv[1:]);meta=json.loads((expanded/'expansion.json').read_text())
assert meta['source_train_sha256']==digest(source/'train.jsonl')
for split in ('val','test'):assert digest(source/(split+'.jsonl'))==digest(expanded/(split+'.jsonl'))
PY
stage=expanded_root_relative
run_trial root-relative-expanded "$EXPANDED" --architecture root-relative-mlp-v2 --context 5 --sampling group-record --augment-transpose --class-balance sqrt --label-smoothing .02
stage=comparison
"$PY" - "$EXP" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);reference=json.loads((p/'reference-evaluation.json').read_text())['validation']
comparisons={}
for name in ['balanced-baseline','root-relative','root-relative-expanded']:
 payload=json.loads((p/(name+'-evaluation.json')).read_text())
 assert payload['validation_manifest_sha256']==json.loads((p/'reference-evaluation.json').read_text())['validation_manifest_sha256']
 result=payload['validation']
 assert result['root_frames']==reference['root_frames'] and result['joint_frames']==reference['joint_frames']
 comparisons[name]=dict(target_style_macro_joint=result['target_style_macro_joint'],macro_joint_delta_pp=100*(result['target_style_macro_joint']-reference['target_style_macro_joint']),root_accuracy=result['root_accuracy'],family_accuracy=result['family_accuracy'],joint_accuracy=result['joint_accuracy'],by_source_style=result['by_source_style'])
(p/'comparison.json').write_text(json.dumps(dict(reference=reference,experiments=comparisons,test_evaluated=False,serving_model_changed=False,warning='Validation-tuned experiments; no accuracy improvement is claimed until these runs actually finish. Do not compare new joint/macro metrics directly with old family-only scores.'),indent=2))
PY
