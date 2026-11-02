#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/chordscope/application/backend
export CHORDSCOPE_DATA=/root/autodl-tmp/chordscope/data
exec /root/miniconda3/envs/chord-api/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
