"""One-shot teacher curriculum against live or local CognonRuntime.

Not a scheduler — run explicitly: python3 -m cognon_v1.evaluation.teacher_curriculum
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
import tempfile

from cognon_v1.core.runtime import CognonRuntime
from cognon_v1.evaluation.examiner import run_exam


CURRICULUM = [
    "helllo",
    "A brin is a container.",
    "A brin is used for holding tools.",
    "A hammer is a tool.",
    "A tool is used for fixing.",
    "What is a hammer used for?",
    "Rain causes puddles.",
    "If rain happens?",
    "Why are puddles?",
    "A wheel is part of a cart.",
    "What is a wheel part of?",
    "A brin is the same as a glorp.",
    "Is brin the same as glorp?",
    "A brin is not a mammal.",
    "Is brin a mammal?",
    "Is brin a container?",
    "floox means brin",
    "please tell me about floox",
    "remember that friction causes heat",
    "Heat causes expansion.",
    "What does friction cause?",
    "when v is 0, y is 1",
    "when v is 1, y is 4",
    "when v is 2, y is 7",
    "what is y when v is 10",
    "when v is 0, y is 2",
    "when v is 1, y is 5",
    "what is y when v is 10",
    "y is twice v",
    "what is y when v is 10",
    "y is 5 more than v",
    "what is y when v is 10",
    "y is half of v",
    "what is y when v is 10",
    "y is 5 more than v",
    "what is v when y is 15",
    "A plum is purple.",
    "A plum is a fruit.",
    "A fruit is sweet.",
    "Is plum purple?",
    "Is plum sweet?",
    "what is plum like",
    "A fire requires oxygen.",
    "A campfire is a fire.",
    "What does campfire require?",
    "Practice enables skill.",
    "Drill is a practice.",
    "What does drill enable?",
    "Dawn happens before noon.",
    "Noon happens before dusk.",
    "Does dawn happen before dusk?",
    "Spark produces flame.",
    "What does spark cause?",
    "A bird can fly.",
    "A kestrel is a bird.",
    "Can a kestrel fly?",
    "What can kestrel do?",
    "y is 25 percent of v",
    "what is y when v is 40",
    "Seed happens before sprout.",
    "Sprout happens before bloom.",
    "Does bloom happen after seed?",
    "draw a brin",
    "compose a song for march",
    "A march is fast.",
    "look up what is a cognon",
    "compare brin and hammer",
    "how many concepts",
    "Why does a flicker appear? How would we know?",
]


def teach_local() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "teach.sqlite")
        replies = []
        for line in CURRICULUM:
            replies.append({"in": line, "out": rt.handle_interaction(line)["response"]["text"][:200]})
        snap = rt.snapshot()
        rt.store.close()
    exam = run_exam()
    return {"mode": "local", "taught": len(replies), "replies": replies[-8:], "exam": exam, "snap_arch": snap.get("architecture")}


def teach_live(base: str = "http://127.0.0.1:8766") -> dict:
    def post(path, data):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.load(r)

    replies = []
    for line in CURRICULUM:
        out = post("/api/interact", {"text": line})["response"]["text"]
        replies.append({"in": line, "out": out[:200]})
    status = json.load(urllib.request.urlopen(base + "/api/status"))
    return {
        "mode": "live",
        "taught": len(replies),
        "replies": replies[-8:],
        "architecture": status.get("architecture"),
        "gestures": status.get("gestures"),
        "objects": status.get("objects"),
    }


if __name__ == "__main__":
    import sys

    if "--live" in sys.argv:
        print(json.dumps(teach_live(), indent=2, default=str))
    else:
        print(json.dumps(teach_local(), indent=2, default=str))
