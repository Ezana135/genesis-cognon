"""Persist candidate entities across frames by shape signature."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .frames import extract_groups


@dataclass
class Entity:
    shape_signature: tuple
    instance_id: str
    position_x: int
    position_y: int
    observation_history: list[dict] = field(default_factory=list)
    identity_status: str = "provisional"


class Tracker:
    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self._next = 1
        self.last_groups: list[dict] = []
        self.ambiguous = False

    def observe(self, frame) -> list[dict[str, Any]]:
        groups = extract_groups(frame)
        events = []
        # Match uniquely by signature
        prev_by_sig: dict[tuple, list[Entity]] = {}
        for e in self.entities.values():
            prev_by_sig.setdefault(e.shape_signature, []).append(e)

        used_ids = set()
        new_entities: dict[str, Entity] = {}
        self.ambiguous = False

        for g in groups:
            sig = g["signature"]
            candidates = [e for e in prev_by_sig.get(sig, []) if e.instance_id not in used_ids]
            if len(candidates) == 1:
                e = candidates[0]
                dx = g["min_x"] - e.position_x
                dy = g["min_y"] - e.position_y
                e.position_x = g["min_x"]
                e.position_y = g["min_y"]
                e.observation_history.append({"dx": dx, "dy": dy, "pos": (g["min_x"], g["min_y"])})
                e.identity_status = "matched"
                used_ids.add(e.instance_id)
                new_entities[e.instance_id] = e
                events.append({"type": "match", "id": e.instance_id, "dx": dx, "dy": dy})
            elif len(candidates) > 1:
                self.ambiguous = True
                events.append({"type": "ambiguous", "signature": sig})
                # do not arbitrarily assign
            else:
                eid = f"E{self._next:03d}"
                self._next += 1
                e = Entity(
                    shape_signature=sig,
                    instance_id=eid,
                    position_x=g["min_x"],
                    position_y=g["min_y"],
                    observation_history=[{"dx": 0, "dy": 0, "pos": (g["min_x"], g["min_y"])}],
                    identity_status="new",
                )
                new_entities[eid] = e
                events.append({"type": "new", "id": eid, "signature": sig})

        # Drop unmatched previous (uncertain if touch/split)
        self.entities = new_entities
        self.last_groups = groups
        return events
