"""ONE-SHOT overnight learner run — DRAFT. Do NOT start without exact founder YES.

Cadence: single manually initiated process, eight elapsed hours, no recurrence,
no LaunchAgent, no keepalive change, no automatic restart.

Start only after the founder authorizes the exact proposal in
research/genesis_v2_development/OVERNIGHT_APPROVAL_REQUEST.md

Usage (after approval):
  cd experiments && python3 -u -m cognon_v1.evaluation.overnight_oneshot \\
      --run-id <id> --hours 8 --config <path-to-frozen-json>

Stop:
  touch <run_dir>/STOP
  or kill the recorded PID
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "research" / "genesis_v2_development"
DEFAULT_CONFIG = REPORT / "OVERNIGHT_RUN_SPEC.json"
BASE = "http://127.0.0.1:8766"


def _rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _alive() -> bool:
    try:
        urllib.request.urlopen(BASE + "/", timeout=3).read(32)
        return True
    except Exception:
        return False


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
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def teach_batch(lines: list[str]) -> list[dict]:
    outs = []
    for line in lines:
        try:
            turn = _post("/api/interact", {"text": line})
            outs.append({"text": line, "response": turn.get("response", {}).get("text")})
        except Exception as e:
            outs.append({"text": line, "error": str(e)})
    return outs


CURRICULUM_BATCHES = [
    [
        "A flarn is a tool.",
        "A flarn is used for scraping.",
        "Tell me what a flarn is used to do.",
        "What is a flarn?",
    ],
    [
        "when v is 1, y is 4",
        "when v is 2, y is 7",
        "when v is 3, y is 10",
        "what is y when v is 5?",
    ],
    [
        "Friction causes heat.",
        "Heat causes expansion.",
        "What does friction cause?",
    ],
    [
        "A zorvox is a mammal.",
        "Actually, a zorvox is a reptile.",
        "What is a zorvox?",
    ],
]

CURRICULUM_FILE = REPORT / "OVERNIGHT_CURRICULUM.json"


def load_curriculum_batches() -> list[list[str]]:
    """Prefer hot-updated JSON curriculum when present (read each episode)."""
    try:
        if CURRICULUM_FILE.is_file():
            data = json.loads(CURRICULUM_FILE.read_text())
            batches = data.get("batches") or []
            if batches:
                return batches
    except Exception:
        pass
    return CURRICULUM_BATCHES


def one_episode(run_dir: Path, episode: int, cfg: dict) -> dict:
    t0 = time.time()
    batches = load_curriculum_batches()
    batch = batches[episode % len(batches)]
    taught = teach_batch(batch)
    # Development transfer pulse (~ every 15 min handled by caller)
    transfer = None
    err = None
    try:
        from cognon_v1.evaluation.transfer_protocol import run_transfer_protocol

        if episode % max(1, int(cfg.get("transfer_every_episodes", 3))) == 0:
            transfer = run_transfer_protocol(seeds=[7])
            (run_dir / f"transfer_ep{episode}.json").write_text(
                json.dumps(transfer, indent=2, default=str)
            )
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    return {
        "episode": episode,
        "elapsed_s": round(time.time() - t0, 2),
        "taught": taught,
        "transfer_claim": (transfer or {}).get("claim") if transfer else None,
        "error": err,
        "rss_mib": round(_rss_mib(), 2),
        "app_alive": _alive(),
    }


def write_heartbeat(run_dir: Path, payload: dict) -> None:
    path = run_dir / "HEARTBEAT.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    journal = run_dir / "journal.jsonl"
    with journal.open("a") as f:
        f.write(json.dumps(payload, default=str) + "\n")


def _reset_app_session() -> None:
    try:
        urllib.request.urlopen(BASE + "/api/resources/reset_session", timeout=10).read(64)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--dry-run", action="store_true", help="one episode then exit")
    args = ap.parse_args(argv)

    if not args.config.is_file():
        print("MISSING_CONFIG", args.config, file=sys.stderr)
        return 2
    cfg = json.loads(args.config.read_text())
    if not cfg.get("authorized"):
        print(
            "REFUSING_START: config.authorized is not true. "
            "Obtain exact founder YES first.",
            file=sys.stderr,
        )
        return 3

    run_dir = REPORT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    deadline = start + args.hours * 3600
    meta = {
        "run_id": args.run_id,
        "pid": os.getpid(),
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start)),
        "deadline_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline)),
        "config_hash": file_hash(args.config),
        "config_path": str(args.config),
        "tz_local": time.strftime("%Z"),
        "limits": cfg.get("resource_limits"),
    }
    (run_dir / "RUN_META.json").write_text(json.dumps(meta, indent=2))
    print("OVERNIGHT_ONESHOT_START", json.dumps(meta), flush=True)

    # Ensure graceful finalization on kill signals (no auto-restart).
    state = {"stop_reason": "deadline", "completed": 0, "episode": 0}

    def _finalize(reason: str) -> None:
        final = {
            **meta,
            "stop_reason": reason,
            "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed_episodes": state["completed"],
            "elapsed_s": round(time.time() - start, 1),
        }
        (run_dir / "RUN_FINAL.json").write_text(json.dumps(final, indent=2))
        print("OVERNIGHT_ONESHOT_END", json.dumps(final), flush=True)

    def _on_signal(signum, _frame) -> None:
        _finalize(f"signal_{signum}")
        raise SystemExit(128 + int(signum))

    import signal

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Wait for app before counting a hard failure (restart races).
    for _ in range(30):
        if _alive():
            break
        time.sleep(1)
    else:
        _finalize("app_8766_down_at_start")
        return 4

    _reset_app_session()
    episode = 0
    completed = 0
    last_transfer = 0.0
    stop_reason = "deadline"
    app_down_streak = 0
    while time.time() < deadline:
        if (run_dir / "STOP").exists():
            stop_reason = "stop_file"
            break
        # Resource ceiling
        rss = _rss_mib()
        lim = float((cfg.get("resource_limits") or {}).get("process_rss_mib") or 4096)
        if rss > lim:
            stop_reason = f"rss_exceeded:{rss}"
            break
        if not _alive():
            app_down_streak += 1
            if app_down_streak >= 3:
                stop_reason = "app_8766_down"
                break
            time.sleep(5)
            continue
        app_down_streak = 0

        episode += 1
        state["episode"] = episode
        # Refresh app session latch each episode so overnight teaching stays live.
        _reset_app_session()
        try:
            ep = one_episode(run_dir, episode, cfg)
            # Count only episodes that produced at least one non-stopped teach reply.
            taught = ep.get("taught") or []
            useful = any(
                isinstance(t, dict)
                and "Stopped:" not in str(t.get("response") or "")
                and not t.get("error")
                for t in taught
            )
            if useful:
                completed += 1
                state["completed"] = completed
        except Exception as e:
            ep = {"episode": episode, "error": str(e), "trace": traceback.format_exc()}
        hb = {
            "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "episode": episode,
            "completed_episodes": completed,
            "seconds_remaining": max(0, int(deadline - time.time())),
            "rss_mib": round(_rss_mib(), 2),
            "app_alive": _alive(),
            "last_episode": ep,
        }
        write_heartbeat(run_dir, hb)
        print(json.dumps({k: hb[k] for k in ("t_utc", "episode", "completed_episodes", "rss_mib")}, default=str), flush=True)

        # Bounded development comparison ~ every 15 minutes
        if time.time() - last_transfer > 15 * 60:
            try:
                from cognon_v1.evaluation.transfer_protocol import write_report

                write_report(run_dir / f"transfer_{int(time.time())}.json")
                last_transfer = time.time()
            except Exception:
                pass

        if args.dry_run:
            stop_reason = "dry_run"
            break
        time.sleep(float(cfg.get("episode_pause_s") or 30))

    state["completed"] = completed
    _finalize(stop_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
