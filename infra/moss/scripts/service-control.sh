#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/chordscope
PIDFILE="$ROOT/logs/moss.pid"
case "${1:-status}" in
  start)
    if curl -sf http://127.0.0.1:30000/health >/dev/null; then echo 'MOSS already healthy'; exit 0; fi
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo 'MOSS is starting; inspect logs/moss-service.log'; exit 0; fi
    nohup bash "$ROOT/scripts/start-moss.sh" > "$ROOT/logs/moss-service.log" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "Started PID $(cat "$PIDFILE"); inspect $ROOT/logs/moss-service.log"
    ;;
  stop)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      pid=$(cat "$PIDFILE")
      if tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'sglang'; then kill -TERM "$pid"; echo "Stopped PID $pid"; else echo 'PID does not belong to SGLang; refusing'; exit 1; fi
    else echo 'No running service'; fi
    ;;
  status)
    curl --connect-timeout 2 --max-time 10 -fsS http://127.0.0.1:30000/health && echo "MOSS healthy"
    ;;
  *) echo 'Usage: service-control.sh start|stop|status'; exit 2;;
esac
