#!/bin/bash
# Downtime watcher for Cognon conversational Genesis on :8766.
# Not a LaunchAgent scheduler — start explicitly once.
# Relunches the app if HTTP dies. Does not touch :8765.

set -u
ROOT="/Users/ezanakavuma/Desktop/Lab/project-genesis/experiments"
LOG="/tmp/cognon_8766_watch.log"
APPLOG="/tmp/cognon_8766.log"
PY="${PYTHON:-/usr/bin/python3}"

echo "$(date -Iseconds) watch_genesis8766 start" >> "$LOG"

while true; do
  if ! curl -s --max-time 2 -o /dev/null http://127.0.0.1:8766/; then
    echo "$(date -Iseconds) DOWN — relaunch" >> "$LOG"
    for p in $(lsof -tiTCP:8766 -sTCP:LISTEN 2>/dev/null); do kill -9 "$p" 2>/dev/null || true; done
    sleep 1
    cd "$ROOT" || exit 1
    nohup env PYTHONUNBUFFERED=1 "$PY" -u -m cognon_v1.app --host 127.0.0.1 --port 8766 >> "$APPLOG" 2>&1 &
    for i in 1 2 3 4 5 6 8 10 12 15 20 25 30; do
      if curl -s --max-time 2 -o /dev/null http://127.0.0.1:8766/; then
        echo "$(date -Iseconds) UP after ${i}" >> "$LOG"
        break
      fi
      sleep 0.5
    done
  fi
  sleep 8
done
