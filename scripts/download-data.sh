#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/chordscope
cd "$ROOT"
mkdir -p datasets logs
# Scope academic acceleration to this download shell and its child processes.
if [[ -f /etc/network_turbo ]]; then source /etc/network_turbo; fi
trap 'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY' EXIT
/root/miniconda3/envs/moss-music/bin/python application/evaluation/download_datasets.py --root "$ROOT/datasets"
