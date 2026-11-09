#!/usr/bin/env bash
# Start both local services; Ctrl+C stops their entire process groups.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
# Optional local settings are shell syntax and are never committed.
if [[ -f "$ROOT/.env.local" ]]; then set -a; source "$ROOT/.env.local"; set +a; fi
RUNTIME="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies"
if ! command -v node >/dev/null 2>&1 && [[ -x "$RUNTIME/node/bin/node" ]]; then export PATH="$RUNTIME/node/bin:$PATH"; fi
if ! command -v pnpm >/dev/null 2>&1 && [[ -x "$RUNTIME/bin/fallback/pnpm" ]]; then export PATH="$RUNTIME/bin/fallback:$PATH"; fi
command -v node >/dev/null 2>&1 || { echo 'Node.js 20.9+ is required. Install Node.js and run again.'; exit 1; }
node -e 'let [a,b]=process.versions.node.split(".").map(Number); process.exit(a>20 || a===20&&b>=9 ? 0 : 1)' || { echo 'Node.js 20.9+ is required.'; exit 1; }
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v conda >/dev/null 2>&1; then
  PREFIX="$(conda run -n "${CONDA_ENV:-chord-api}" python -c 'import sys; print(sys.prefix)' 2>/dev/null || true)"
  if [[ -x "$PREFIX/bin/python" ]]; then PY="$PREFIX/bin/python"; else
    conda create -y -p "$ROOT/.venv" python=3.12 pip
    PY="$ROOT/.venv/bin/python"
  fi
else
  echo 'Conda not found; using a local Python virtual environment.'
  python3 -m venv "$ROOT/.venv"
  PY="$ROOT/.venv/bin/python"
fi
# Python.org builds may not include locally trusted macOS certificate roots.
# Use the OS trust store for package downloads without disabling verification.
if [[ "$(uname -s)" == Darwin && -z "${PIP_CERT:-}" ]]; then
  mkdir -p "$ROOT/cache"
  "$PY" - "$ROOT/cache/system-ca.pem" <<'CERTS'
from pathlib import Path
import subprocess, sys
bundle = Path('/etc/ssl/cert.pem').read_bytes()
for keychain in ('/Library/Keychains/System.keychain', '/System/Library/Keychains/SystemRootCertificates.keychain'):
    bundle += subprocess.run(['/usr/bin/security','find-certificate','-a','-p',keychain],capture_output=True,check=True).stdout
Path(sys.argv[1]).write_bytes(bundle)
CERTS
  export PIP_CERT="$ROOT/cache/system-ca.pem"
fi
if ! "$PY" -c 'import fastapi,uvicorn,httpx,multipart,soundfile,numpy' >/dev/null 2>&1; then
  "$PY" -m pip install -r "$ROOT/backend/requirements.txt"
fi
# A clean checkout includes the verified CPU model. Explicit settings take precedence.
BUNDLED_MODEL="$ROOT/model_artifacts/lightweight"
if [[ -z "${ANALYSIS_ENGINE:-}" && -f "$BUNDLED_MODEL/manifest.json" ]]; then
  export ANALYSIS_ENGINE=lightweight
fi
if [[ "${ANALYSIS_ENGINE:-}" == lightweight ]]; then
  export LIGHTWEIGHT_MODEL_DIR="${LIGHTWEIGHT_MODEL_DIR:-$BUNDLED_MODEL}"
  export LIGHTWEIGHT_PYTHON="${LIGHTWEIGHT_PYTHON:-$PY}"
  if ! "$LIGHTWEIGHT_PYTHON" -c 'import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(x) for x in ("torch","numpy","soundfile")) else 1)' >/dev/null 2>&1; then
    "$LIGHTWEIGHT_PYTHON" -m pip install -r "$ROOT/training/requirements.txt"
  fi
fi
if [[ -z "${FFMPEG_BIN:-}" ]]; then
  if command -v ffmpeg >/dev/null 2>&1; then FFMPEG_BIN="$(command -v ffmpeg)"
  elif [[ -x /root/miniconda3/envs/moss-music/bin/ffmpeg ]]; then FFMPEG_BIN=/root/miniconda3/envs/moss-music/bin/ffmpeg
  else
    if ! "$PY" -c 'import imageio_ffmpeg' >/dev/null 2>&1; then "$PY" -m pip install 'imageio-ffmpeg>=0.6,<1'; fi
    FFMPEG_BIN="$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  fi
fi
export FFMPEG_BIN
[[ -x "$FFMPEG_BIN" ]] || { echo 'FFMPEG_BIN must point to an executable FFmpeg binary.'; exit 1; }
if command -v pnpm >/dev/null 2>&1; then PM="$(command -v pnpm)"; else
  command -v corepack >/dev/null 2>&1 || { echo 'Install pnpm or enable Corepack, then run again.'; exit 1; }
  PM=corepack
fi
if [[ "$PM" == corepack ]]; then
  (cd frontend; corepack pnpm install --frozen-lockfile)
else
  (cd frontend; "$PM" install --frozen-lockfile)
fi
exec "$PY" "$ROOT/scripts/dev_launcher.py" --root "$ROOT" --package-manager "$PM"
