"""Right/wrong feedback training against live Cognon.

One-shot (not overnight). Forces predict → confirm/contradict → revise.
  python3 -m cognon_v1.evaluation.feedback_flood --port 8767 --trials 200
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path


AFFINES = [
    (2, 0), (3, 1), (3, 2), (4, 1), (5, 0), (1, 7), (2, 5), (7, 1),
    (1, -1), (6, 0), (8, 2), (0.5, 1),
]

COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white"]
KINDS = [
    ("zarp", "tool"), ("mirk", "animal"), ("plon", "fruit"), ("vek", "vehicle"),
    ("nori", "bird"), ("tash", "fish"), ("bril", "container"), ("odox", "metal"),
]


def post(base: str, path: str, text: str, session_id: str, modality: str = "TEXT") -> dict:
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps({
                    "text": text,
                    "session_id": session_id,
                    "modality": modality,
                    "source_id": "feedback_flood",
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.15 * (attempt + 1))
    assert last_err is not None
    raise last_err


def text_of(payload: dict) -> str:
    if isinstance(payload.get("text"), str):
        return payload["text"]
    return str((payload.get("response") or {}).get("text") or "")


def residual_of(payload: dict):
    deriv = (payload.get("response") or payload).get("derivation") or {}
    delta = deriv.get("outcome_delta") or {}
    return delta.get("residual")


def reset_resources(base: str) -> None:
    try:
        req = urllib.request.Request(
            f"{base}/api/resources/reset_session",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def numeric_trial(base: str, rng: random.Random, trial: int, journal) -> dict:
    """Teach two points, predict, then confirm or contradict."""
    a, b = AFFINES[trial % len(AFFINES)]
    # unique var pair per trial so bindings do not clobber
    xname = chr(ord("a") + (trial % 10))
    yname = chr(ord("n") + (trial % 10))
    if xname == yname:
        yname = "z"
    sid = f"fb_num_{trial}"
    xs = [1, 2, 3, 4, 5, 6, 8]
    rng.shuffle(xs)
    x1, x2, xq = xs[0], xs[1], xs[2]
    y1, y2 = a * x1 + b, a * x2 + b
    yq_true = a * xq + b
    if float(y1).is_integer():
        y1 = int(y1)
    if float(y2).is_integer():
        y2 = int(y2)
    if float(yq_true).is_integer():
        yq_true = int(yq_true)

    steps = []
    for line in (
        f"when {xname} is {x1}, {yname} is {y1}",
        f"when {xname} is {x2}, {yname} is {y2}",
    ):
        p = post(base, "/api/interact", line, sid)
        steps.append({"in": line, "out": text_of(p)[:200]})

    ask = f"what is {yname} when {xname} is {xq}"
    pred = post(base, "/api/interact", ask, sid)
    pred_text = text_of(pred)
    steps.append({"in": ask, "out": pred_text[:220]})
    m = re.search(rf"{yname}\s*=\s*(-?\d+(?:\.\d+)?)", pred_text)
    predicted = m.group(1) if m else None

    mode = "confirm" if (trial % 3) else "contradict"
    # every 3rd trial: give a wrong outcome first, then the true one
    if mode == "confirm":
        # Prefer explicit 'correct' when prediction matches truth
        if predicted is not None and abs(float(predicted) - float(yq_true)) < 1e-9:
            fb = post(base, "/api/interact", "correct", sid)
            steps.append({"in": "correct", "out": text_of(fb)[:220], "residual": residual_of(fb)})
            ok = "Right" in text_of(fb) or residual_of(fb) == 0
        else:
            line = f"when {xname} is {xq}, {yname} is {yq_true}"
            fb = post(base, "/api/interact", line, sid)
            steps.append({"in": line, "out": text_of(fb)[:220], "residual": residual_of(fb)})
            ok = "Right" in text_of(fb) or "candidate rule" in text_of(fb).lower()
        # holdout ask
        xh = xs[3]
        yh = a * xh + b
        if float(yh).is_integer():
            yh = int(yh)
        hold = f"what is {yname} when {xname} is {xh}"
        hp = post(base, "/api/interact", hold, sid)
        steps.append({"in": hold, "out": text_of(hp)[:220]})
        hold_ok = str(yh) in text_of(hp)
        return {
            "kind": "numeric_confirm", "ok": bool(ok and hold_ok),
            "predicted": predicted, "truth": yq_true, "hold_ok": hold_ok, "steps": steps,
        }

    # contradict: give a false outcome, then correct it
    y_wrong = yq_true + (3 if yq_true >= 0 else -3)
    line_w = f"when {xname} is {xq}, {yname} is {y_wrong}"
    bad = post(base, "/api/interact", line_w, sid)
    steps.append({"in": line_w, "out": text_of(bad)[:220], "residual": residual_of(bad)})
    wrong_marked = "Wrong" in text_of(bad) or (residual_of(bad) not in (None, 0))
    # true correction with replace semantics via correct API
    line_t = f"when {xname} is {xq}, {yname} is {yq_true}"
    good = post(base, "/api/correct", line_t, sid)
    steps.append({"in": "CORRECTION " + line_t, "out": text_of(good)[:220]})
    # another point to rebuild
    x3, y3 = xs[4], a * xs[4] + b
    if float(y3).is_integer():
        y3 = int(y3)
    rebuild = post(base, "/api/interact", f"when {xname} is {x3}, {yname} is {y3}", sid)
    steps.append({"in": f"when {xname} is {x3}, {yname} is {y3}", "out": text_of(rebuild)[:220]})
    # ask again on a fresh holdout
    xh = xs[5]
    yh = a * xh + b
    if float(yh).is_integer():
        yh = int(yh)
    hold = f"what is {yname} when {xname} is {xh}"
    hp = post(base, "/api/interact", hold, sid)
    steps.append({"in": hold, "out": text_of(hp)[:220]})
    hold_ok = str(yh) in text_of(hp)
    return {
        "kind": "numeric_contradict",
        "ok": bool(wrong_marked and hold_ok),
        "wrong_marked": wrong_marked,
        "hold_ok": hold_ok,
        "predicted": predicted,
        "truth": yq_true,
        "steps": steps,
    }


def relation_trial(base: str, rng: random.Random, trial: int) -> dict:
    """Teach a wrong fact, get asked, correct it, verify."""
    sid = f"fb_rel_{trial}"
    steps = []
    if trial % 2 == 0:
        thing = f"gleam{trial}"
        wrong_c, right_c = rng.sample(COLORS, 2)
        for line, path in (
            (f"{thing} is {wrong_c}", "/api/interact"),
            (f"what color is {thing}?", "/api/interact"),
            (f"actually {thing} is {right_c}", "/api/correct"),
            (f"what color is {thing}?", "/api/interact"),
            (f"{thing} is not {wrong_c}", "/api/interact"),
            (f"is {thing} {wrong_c}?", "/api/interact"),
            (f"is {thing} {right_c}?", "/api/interact"),
        ):
            p = post(base, path, line, sid)
            steps.append({"in": line, "out": text_of(p)[:200], "path": path})
            time.sleep(0.02)
        final = steps[3]["out"].lower()
        denied = steps[5]["out"].lower()
        affirmed = steps[6]["out"].lower()
        ok = (
            right_c in final
            and ("no" in denied or "not" in denied)
            and "yes" in affirmed
        )
        return {"kind": "color_correct", "ok": ok, "right": right_c, "wrong": wrong_c, "steps": steps}

    child, parent = KINDS[trial % len(KINDS)]
    child = f"{child}{trial}"
    wrong_parent = "mineral" if parent != "mineral" else "tool"
    for line, path in (
        (f"{child} is a {wrong_parent}", "/api/interact"),
        (f"is a {child} a {wrong_parent}?", "/api/interact"),
        (f"actually {child} is a {parent}", "/api/correct"),
        (f"what is a {child}?", "/api/interact"),
        (f"is a {child} a {parent}?", "/api/interact"),
    ):
        p = post(base, path, line, sid)
        steps.append({"in": line, "out": text_of(p)[:200], "path": path})
    ok = parent in steps[3]["out"].lower() and "yes" in steps[4]["out"].lower()
    return {"kind": "isa_correct", "ok": ok, "parent": parent, "steps": steps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"
    out = Path(args.out) if args.out else Path(
        "/Users/ezanakavuma/Desktop/Lab/project-genesis-review/research/"
        "genesis_v2_development/runs/feedback_flood"
    )
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "PROGRESS.json"
    final_path = out / "FINAL.json"
    journal_path = out / "journal.jsonl"

    rng = random.Random(args.seed)
    reset_resources(base)
    started = time.time()
    results = []
    n_ok = n_num = n_rel = 0

    with journal_path.open("w", encoding="utf-8") as journal:
        for i in range(args.trials):
            if i % 40 == 0:
                reset_resources(base)
            try:
                if i % 2 == 0:
                    r = numeric_trial(base, rng, i, journal)
                    n_num += 1
                else:
                    r = relation_trial(base, rng, i)
                    n_rel += 1
                err = None
            except Exception as exc:  # noqa: BLE001
                r = {"kind": "error", "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                err = str(exc)
            results.append(r)
            if r.get("ok"):
                n_ok += 1
            journal.write(json.dumps({"i": i, **{k: v for k, v in r.items() if k != "steps"}, "err": err}, ensure_ascii=False) + "\n")
            journal.write(json.dumps({"i": i, "steps": r.get("steps", [])}, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == args.trials:
                try:
                    status = json.load(urllib.request.urlopen(f"{base}/api/status", timeout=20))
                    counts = (status.get("briefing") or {}).get("counts")
                except Exception:
                    counts = None
                progress = {
                    "i": i + 1,
                    "trials": args.trials,
                    "ok": n_ok,
                    "ok_rate": round(n_ok / (i + 1), 4),
                    "numeric_trials": n_num,
                    "relation_trials": n_rel,
                    "elapsed_s": round(time.time() - started, 1),
                    "counts": counts,
                    "recent": [
                        {"kind": x.get("kind"), "ok": x.get("ok")} for x in results[-8:]
                    ],
                }
                progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(
                    f"[{i+1}/{args.trials}] ok={n_ok}/{i+1} ({progress['ok_rate']}) "
                    f"counts={counts}",
                    flush=True,
                )

    # Final exam: fresh numeric with wrong then right
    exam = []
    sid = "fb_exam"
    for line in (
        "when v is 1, y is 3",
        "when v is 2, y is 5",
        "what is y when v is 4",
    ):
        p = post(base, "/api/interact", line, sid)
        exam.append({"in": line, "out": text_of(p)})
    # deliberately wrong outcome first
    p = post(base, "/api/interact", "when v is 4, y is 99", sid)
    exam.append({"in": "when v is 4, y is 99", "out": text_of(p), "residual": residual_of(p)})
    p = post(base, "/api/correct", "when v is 4, y is 9", sid)
    exam.append({"in": "CORRECTION when v is 4, y is 9", "out": text_of(p)})
    p = post(base, "/api/interact", "when v is 3, y is 7", sid)
    exam.append({"in": "when v is 3, y is 7", "out": text_of(p)})
    p = post(base, "/api/interact", "what is y when v is 5", sid)
    exam.append({"in": "what is y when v is 5", "out": text_of(p)})
    p = post(base, "/api/interact", "correct", sid)
    exam.append({"in": "correct", "out": text_of(p), "residual": residual_of(p)})

    # relation exam
    for line, path in (
        ("quorra is green", "/api/interact"),
        ("what color is quorra?", "/api/interact"),
        ("wrong, it's violet", "/api/correct"),
        ("what color is quorra?", "/api/interact"),
        ("is quorra green?", "/api/interact"),
        ("quorra is not green", "/api/interact"),
        ("is quorra green?", "/api/interact"),
    ):
        p = post(base, path, line, "fb_exam_rel")
        exam.append({"in": line, "out": text_of(p)})

    try:
        status = json.load(urllib.request.urlopen(f"{base}/api/status", timeout=20))
    except Exception as exc:  # noqa: BLE001
        status = {"error": str(exc)}

    final = {
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - started, 1),
        "trials": args.trials,
        "ok": n_ok,
        "ok_rate": round(n_ok / args.trials, 4) if args.trials else None,
        "exam": exam,
        "briefing": (status.get("briefing") if isinstance(status, dict) else None),
        "by_kind": {},
    }
    for r in results:
        k = r.get("kind") or "unknown"
        bucket = final["by_kind"].setdefault(k, {"n": 0, "ok": 0})
        bucket["n"] += 1
        bucket["ok"] += int(bool(r.get("ok")))
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("DONE", json.dumps({
        "ok_rate": final["ok_rate"], "by_kind": final["by_kind"],
        "counts": (final.get("briefing") or {}).get("counts"), "out": str(out),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
