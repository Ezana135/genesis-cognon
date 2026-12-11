"""Learnable object signatures from numerical frames — supplied matcher, taught labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
import uuid

from cognon_v1.perception.frames import extract_groups


@dataclass
class ObjectExample:
    example_id: str
    label: str
    signature: tuple
    positive: bool = True


@dataclass
class ObjectLibrary:
    examples: list[ObjectExample] = field(default_factory=list)

    def add_from_frame(
        self, label: str, frame: Sequence[Sequence[int]], *, positive: bool = True, value: int | None = None
    ) -> dict[str, Any]:
        groups = extract_groups(frame)
        if value is not None:
            groups = [g for g in groups if g.get("value") == value]
        if not groups:
            return {"status": "empty_frame", "example_id": None}
        # largest group as primary object
        g = max(groups, key=lambda x: x["size"])
        eid = "oex_" + str(uuid.uuid4())[:8]
        self.examples.append(
            ObjectExample(
                example_id=eid,
                label=label,
                signature=tuple(g["signature"]),
                positive=positive,
            )
        )
        return {
            "status": "taught",
            "example_id": eid,
            "label": label,
            "signature": list(g["signature"]),
            "size": g["size"],
        }

    def classify_frame(self, frame: Sequence[Sequence[int]]) -> dict[str, Any]:
        groups = extract_groups(frame)
        if not groups:
            return {"label": None, "status": "empty_frame"}
        hits = []
        for g in groups:
            sig = tuple(g["signature"])
            best_pos = None
            for ex in self.examples:
                if ex.signature != sig:
                    continue
                if ex.positive:
                    best_pos = ex.label
                else:
                    best_pos = None
                    break
            if best_pos:
                hits.append({"label": best_pos, "size": g["size"], "signature": list(sig)})
        if not hits:
            return {"label": None, "status": "unrecognized", "groups": len(groups)}
        # prefer largest hit
        hits.sort(key=lambda h: h["size"], reverse=True)
        return {"label": hits[0]["label"], "status": "recognized", "hits": hits}

    def to_dict(self) -> dict:
        return {
            "examples": [
                {
                    "example_id": e.example_id,
                    "label": e.label,
                    "signature": list(e.signature),
                    "positive": e.positive,
                }
                for e in self.examples
            ]
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectLibrary":
        lib = cls()
        for e in d.get("examples") or []:
            lib.examples.append(
                ObjectExample(
                    example_id=e["example_id"],
                    label=e["label"],
                    signature=tuple(tuple(p) for p in e["signature"]),
                    positive=bool(e.get("positive", True)),
                )
            )
        return lib
