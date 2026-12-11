"""One-shot overnight development pass: teach → exam → report.

Not a recurring scheduler. Run explicitly when expanding Genesis.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from cognon_v1.evaluation.examiner import run_exam
from cognon_v1.evaluation.teacher_curriculum import teach_live, teach_local


def main() -> dict:
    t0 = time.time()
    local = teach_local()
    live = None
    try:
        live = teach_live()
    except Exception as e:
        live = {"error": str(e)}
    exam = local["exam"]
    out = {
        "elapsed_s": time.time() - t0,
        "all_yes": exam.get("all_yes"),
        "yes_count": exam.get("yes_count"),
        "no_count": exam.get("no_count"),
        "results": [
            {"capability": r["capability"], "verdict": r["verdict"]} for r in exam.get("results") or []
        ],
        "live": {
            "taught": (live or {}).get("taught"),
            "architecture": (live or {}).get("architecture"),
            "error": (live or {}).get("error"),
        },
        "timestamp": exam.get("timestamp"),
    }
    report = Path(__file__).resolve().parents[3] / "research" / "genesis_v2_development" / "OVERNIGHT_LOOP_LAST.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=str))
