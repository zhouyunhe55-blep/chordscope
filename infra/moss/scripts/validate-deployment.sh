#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/chordscope
cd "$ROOT"
source scripts/runtime-env.sh
download_pid=${1:-}
setup_pid=${2:-}
is_running() { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; }
while is_running "$download_pid" || is_running "$setup_pid"; do sleep 5; done
python scripts/check-runtime.py
python scripts/verify-model.py
python - <<'PY'
import json, sys, torch, torchaudio
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/chordscope/MOSS-Music')
from src.audio_io import load_audio
x=load_audio('/root/autodl-tmp/chordscope/samples/tonghua-20s.wav',16000)
r={'valid':len(x)==320000,'sample_rate':16000,'samples':len(x),'finite':bool(torch.isfinite(torch.from_numpy(x)).all())}
Path('reports/audio-decode.json').write_text(json.dumps(r,indent=2))
print(r)
assert r['valid'] and r['finite']
PY
bash scripts/service-control.sh start
for attempt in $(seq 1 120); do
 if curl -sf --max-time 2 http://127.0.0.1:30000/health > /dev/null; then break; fi
 if ! kill -0 "$(cat logs/moss.pid)" 2>/dev/null; then tail -60 logs/moss-service.log; exit 1; fi
 sleep 5
done
bash scripts/service-control.sh status
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > reports/gpu-samples.csv &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
set +e
python scripts/infer-chords.py samples/synthetic-C-Am-F-G.wav --output reports/synthetic-native-chords.json
synthetic_status=$?
python scripts/infer-chords.py samples/tonghua-20s.wav --output reports/tonghua-native-chords.json
music_status=$?
set -e
export SYNTHETIC_STATUS=$synthetic_status MUSIC_STATUS=$music_status
python - <<'PY'
import datetime,json,os
from pathlib import Path
report={'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'http_health':True,'synthetic_exit':int(os.environ['SYNTHETIC_STATUS']),'music_exit':int(os.environ['MUSIC_STATUS'])}
for key,path in [('synthetic','reports/synthetic-native-chords.json'),('music','reports/tonghua-native-chords.json')]:
 p=Path(path)
 if p.exists():
  d=json.loads(p.read_text()); report[key]={'parse_status':d['parse_status'],'elapsed_seconds':d['elapsed_seconds'],'audio_duration':d['audio']['duration'],'chord_count':len(d['chords'] or [])}
Path('reports/native-smoke-summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
PY
echo DEPLOYMENT_VALIDATION_FINISHED
