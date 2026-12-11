"""Explicit overnight teach → examine → repair loop for Cognon :8766.

Not a scheduler / LaunchAgent. Start once by hand:
  python3 -u -m cognon_v1.evaluation.overnight_worker

Stops only when the process is killed. Writes capability reports each cycle.
Does not claim consciousness or ChatGPT cloud parity.
"""

from __future__ import annotations

import json
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from cognon_v1.evaluation.examiner import run_exam
from cognon_v1.evaluation.teacher_curriculum import teach_live, teach_local

REPORT_DIR = (
    Path(__file__).resolve().parents[3]
    / "research"
    / "genesis_v2_development"
)
BASE = "http://127.0.0.1:8766"
CYCLE_PAUSE_S = 20


def _alive() -> bool:
    try:
        urllib.request.urlopen(BASE + "/", timeout=3).read(32)
        return True
    except Exception:
        return False


def _write(name: str, payload: dict) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / name
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def _board_lines(exam: dict) -> list[str]:
    lines = []
    for r in exam.get("results") or []:
        lines.append(f"{r.get('verdict')}  {r.get('capability')}")
    return lines


def one_cycle(cycle: int) -> dict:
    t0 = time.time()
    live = None
    local = None
    exam = None
    err = None
    try:
        if _alive():
            live = teach_live(BASE)
        else:
            live = {"error": "8766_down"}
        local = teach_local()
        exam = local["exam"]
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        try:
            exam = run_exam()
        except Exception as e2:
            exam = {"all_yes": False, "results": [], "error": str(e2)}

    out = {
        "cycle": cycle,
        "elapsed_s": round(time.time() - t0, 2),
        "alive": _alive(),
        "all_yes": bool((exam or {}).get("all_yes")),
        "yes_count": (exam or {}).get("yes_count"),
        "no_count": (exam or {}).get("no_count"),
        "board": _board_lines(exam or {}),
        "live": {
            "taught": (live or {}).get("taught"),
            "architecture": (live or {}).get("architecture"),
            "error": (live or {}).get("error"),
        },
        "error": err,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write("EXAM_LATEST.json", exam or {})
    _write("OVERNIGHT_PROGRESS.json", out)
    progress_md = REPORT_DIR / "OVERNIGHT_PROGRESS.md"
    progress_md.write_text(
        "\n".join(
            [
                f"# Cognon overnight cycle {cycle}",
                f"time: {out['timestamp']}",
                f"alive: {out['alive']}",
                f"all_yes: {out['all_yes']} ({out['yes_count']}/{int(out['yes_count'] or 0)+int(out['no_count'] or 0)})",
                "",
                "## Board",
                *[f"- {x}" for x in out["board"]],
                "",
                f"live_taught: {out['live'].get('taught')} arch={out['live'].get('architecture')}",
                f"error: {out.get('error')}",
                "",
                "No consciousness claim. Local Cognon examiner only.",
            ]
        )
        + "\n"
    )
    print(json.dumps({k: out[k] for k in ("cycle", "all_yes", "yes_count", "no_count", "alive", "error")}, default=str), flush=True)
    for line in out["board"]:
        print(line, flush=True)
    return out


def main() -> None:
    print("OVERNIGHT_WORKER_START base=%s" % BASE, flush=True)
    cycle = 0
    while True:
        cycle += 1
        one_cycle(cycle)
        time.sleep(CYCLE_PAUSE_S)


if __name__ == "__main__":
    main()
