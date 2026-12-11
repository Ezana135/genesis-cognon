#!/bin/bash
# Optional downtime watcher for Cognon demo on :8766.
# Not a LaunchAgent — start explicitly. Relunches the app if HTTP dies.

set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="${LOG:-/tmp/cognon_8766_watch.log}"
APPLOG="${APPLOG:-/tmp/cognon_8766.log}"
PY="${PYTHON:-python3}"
PORT="${PORT:-8766}"

echo "$(date -Iseconds) watch_cognon start root=$ROOT port=$PORT" >> "$LOG"

while true; do
  if ! curl -s --max-time 2 -o /dev/null "http://127.0.0.1:${PORT}/"; then
    echo "$(date -Iseconds) DOWN — relaunch" >> "$LOG"
    for p in $(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null); do kill -9 "$p" 2>/dev/null || true; done
    sleep 1
    cd "$ROOT" || exit 1
    nohup env PYTHONUNBUFFERED=1 PYTHONPATH=. "$PY" -u -m cognon_v1.app --host 127.0.0.1 --port "$PORT" >> "$APPLOG" 2>&1 &
    for i in 1 2 3 4 5 6 8 10 12 15 20 25 30; do
      if curl -s --max-time 2 -o /dev/null "http://127.0.0.1:${PORT}/"; then
        echo "$(date -Iseconds) UP after ${i}" >> "$LOG"
        break
      fi
      sleep 0.5
    done
  fi
  sleep 8
done
