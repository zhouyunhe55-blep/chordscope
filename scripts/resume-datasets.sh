#!/usr/bin/env bash
set -uo pipefail
ROOT=/root/autodl-tmp/chordscope
cd "$ROOT"
exec >> "$ROOT/logs/datasets-supervisor.log" 2>&1
printf '\n[%s] Starting resumable downloads\n' "$(date -Is)"
# Use direct connections by default; opt in with DATASET_NETWORK=accelerated.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
if [[ "${DATASET_NETWORK:-direct}" == "accelerated" ]]; then
  source /etc/network_turbo >/dev/null 2>&1
fi
printf '[%s] Network route: %s\n' "$(date -Is)" "${DATASET_NETWORK:-direct}"
trap 'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY' EXIT
/root/miniconda3/envs/chord-api/bin/python application/evaluation/finalize_downloads.py --root "$ROOT/datasets" --progress "$ROOT/application/进度.md" >> logs/datasets-verify.log 2>&1 &
VERIFY_PID=$!
download() {
  local name="$1" record="$2" log="$3"
  local attempt=0
  while [[ ! -f "$ROOT/datasets/$name" ]]; do
    attempt=$((attempt+1))
    printf '[%s] %s attempt=%s\n' "$(date -Is)" "$name" "$attempt"
    aria2c -c -x 8 -s 8 --auto-file-renaming=false --file-allocation=none --max-tries=30 --retry-wait=15 --connect-timeout=30 --timeout=120 --console-log-level=warn --summary-interval=60 -d "$ROOT/datasets" -o "$name.part" "https://zenodo.org/records/$record/files/$name?download=1" >> "$ROOT/logs/$log" 2>&1
    code=$?
    printf '[%s] %s downloader_exit=%s\n' "$(date -Is)" "$name" "$code"
    if [[ "$code" == 0 ]]; then return 0; fi
    if [[ "$attempt" -ge 100 ]]; then return "$code"; fi
    sleep 60
  done
}
download JazzSAMBA-sync.zip 22943963 jazz-download.log &
JAZZ_PID=$!
download RWC-CGJPR.zip 17177919 rock-download.log &
ROCK_PID=$!
wait "$JAZZ_PID"; JAZZ_EXIT=$?
wait "$ROCK_PID"; ROCK_EXIT=$?
printf '[%s] Transfers finished jazz=%s rock=%s; awaiting integrity checks\n' "$(date -Is)" "$JAZZ_EXIT" "$ROCK_EXIT"
wait "$VERIFY_PID"
printf '[%s] Integrity watcher finished; inspect datasets/status.json\n' "$(date -Is)"
