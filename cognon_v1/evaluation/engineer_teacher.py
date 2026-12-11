"""Parallel engineer teacher — feeds fresh curriculum while overnight oneshot runs.

Does not replace the oneshot. No LaunchAgent. Stop with STOP file in its run dir
or kill the recorded PID.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8766"
REPORT = Path(__file__).resolve().parents[3] / "research" / "genesis_v2_development"
CURRICULUM = REPORT / "OVERNIGHT_CURRICULUM.json"


def _post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def _get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read().decode())


def _alive() -> bool:
    try:
        urllib.request.urlopen(BASE + "/", timeout=3).read(32)
        return True
    except Exception:
        return False


def load_batches() -> list[list[str]]:
    if CURRICULUM.is_file():
        data = json.loads(CURRICULUM.read_text())
        batches = data.get("batches") or []
        if batches:
            return batches
    return [["Hello."]]


def main() -> int:
    run_id = os.environ.get("ENGINEER_TEACHER_RUN_ID", "engineer_teacher_live")
    run_dir = REPORT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + float(os.environ.get("ENGINEER_TEACHER_HOURS", "6")) * 3600
    pause = float(os.environ.get("ENGINEER_TEACHER_PAUSE_S", "45"))
    journal = run_dir / "journal.jsonl"
    (run_dir / "RUN_META.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "pid": os.getpid(),
                "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "deadline_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline)
                ),
                "curriculum": str(CURRICULUM),
            },
            indent=2,
        )
    )
    print("ENGINEER_TEACHER_START", os.getpid(), flush=True)
    ep = 0
    while time.time() < deadline:
        if (run_dir / "STOP").exists():
            break
        if not _alive():
            time.sleep(10)
            continue
        try:
            _get("/api/resources/reset_session")
        except Exception:
            pass
        batches = load_batches()
        batch = batches[ep % len(batches)]
        # Rotate entity names slightly so repeats still add evidence diversity
        suffix = f" n{ep}" if ep > len(batches) else ""
        taught = []
        for line in batch:
            try:
                path = "/api/correct" if line.lower().startswith("actually") else "/api/interact"
                turn = _post(path, {"text": line})
                taught.append(
                    {
                        "text": line,
                        "response": (turn.get("response") or {}).get("text"),
                    }
                )
            except Exception as e:
                taught.append({"text": line, "error": str(e)})
        ep += 1
        rec = {
            "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "episode": ep,
            "taught": taught,
            "seconds_remaining": max(0, int(deadline - time.time())),
        }
        with journal.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        (run_dir / "HEARTBEAT.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps({"episode": ep, "n": len(taught)}), flush=True)
        time.sleep(pause)
    (run_dir / "RUN_FINAL.json").write_text(
        json.dumps(
            {
                "stop_reason": "deadline_or_stop",
                "episodes": ep,
                "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
    )
    print("ENGINEER_TEACHER_END", ep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
