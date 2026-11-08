#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/chordscope/application/backend
export CHORDSCOPE_DATA=/root/autodl-tmp/chordscope/data
if [[ -f /root/autodl-tmp/chordscope/models/chordscope-lightweight/current/manifest.json ]]; then
  export ANALYSIS_ENGINE="${ANALYSIS_ENGINE:-lightweight}"
  export LIGHTWEIGHT_MODEL_DIR="${LIGHTWEIGHT_MODEL_DIR:-/root/autodl-tmp/chordscope/models/chordscope-lightweight/current}"
  export LIGHTWEIGHT_PYTHON="${LIGHTWEIGHT_PYTHON:-/root/miniconda3/envs/moss-music/bin/python}"
fi
exec /root/miniconda3/envs/chord-api/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
