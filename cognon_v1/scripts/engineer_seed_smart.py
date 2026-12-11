#!/usr/bin/env python3
"""One-shot engineer seed into the live Cognon mind (:8768).

Teaches the curated world fabric as real relations so Cognon units mint.
Not an overnight self-teach loop. Stop by killing this process.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.core.world_fabric import FABRIC  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8768"


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def phrase(subj: str, rel: str, obj: str) -> str:
    if rel == "MEANS":
        return f"{subj} means {obj}."
    if rel == "IS_A":
        article = "an" if obj[:1].lower() in "aeiou" else "a"
        return f"A {subj} is {article} {obj}."
    if rel == "HAS_PROPERTY":
        return f"{subj} has {obj}."
    if rel == "PART_OF":
        return f"{subj} is part of {obj}."
    if rel == "LOCATED_IN":
        return f"{subj} is in {obj}."
    if rel == "USED_FOR":
        return f"{subj} is used for {obj}."
    if rel == "CAUSES":
        return f"{subj} causes {obj}."
    if rel == "REQUIRES":
        return f"{subj} requires {obj}."
    if rel == "ENABLES":
        return f"{subj} enables {obj}."
    if rel == "CAN":
        return f"{subj} can {obj}."
    if rel == "SAME_AS":
        return f"{subj} is the same as {obj}."
    if rel == "DIFFERENT_FROM":
        return f"{subj} differs from {obj}."
    return f"{subj} {rel.lower().replace('_', ' ')} {obj}."


def main() -> int:
    print("ENGINEER_SEED_START", BASE, "triples", len(FABRIC), flush=True)
    ok = 0
    fail = 0
    for i, (subj, rel, obj) in enumerate(FABRIC, 1):
        text = phrase(subj, rel, obj)
        try:
            turn = post("/api/interact", {"text": text, "session_id": "engineer_seed"})
            resp = (turn.get("response") or {}).get("text") or ""
            ok += 1
            if i % 25 == 0 or i == len(FABRIC):
                print(json.dumps({"i": i, "ok": ok, "fail": fail, "last": text, "resp": resp[:120]}), flush=True)
        except Exception as e:
            fail += 1
            print(json.dumps({"i": i, "error": str(e), "text": text}), flush=True)
            time.sleep(0.2)
        time.sleep(0.01)
    # Prove probes
    probes = [
        "what is electricity?",
        "what is philosophy?",
        "what is critical thinking?",
        "what is epistemology?",
        "what is consciousness?",
        "what is life?",
        "what am i",
        "look up falsification",
    ]
    results = []
    for q in probes:
        try:
            turn = post("/api/interact", {"text": q, "session_id": "engineer_prove"})
            results.append({"q": q, "a": ((turn.get("response") or {}).get("text") or "")[:240]})
        except urllib.error.URLError as e:
            results.append({"q": q, "error": str(e)})
    print(json.dumps({"done": True, "ok": ok, "fail": fail, "probes": results}, indent=2), flush=True)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
