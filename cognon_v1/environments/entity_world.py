"""Multi-entity world with independently varying hidden properties.

Evaluator knows ground truth. Genesis sees only observations / interventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import random


PROPERTIES = ("mass", "charge", "hue")  # unfamiliar labels to the learner as indices


@dataclass
class EntityWorld:
    seed: int = 0
    n_entities: int = 4
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        # ground truth: entity_id -> property -> value
        self.truth: dict[str, dict[str, float]] = {}
        for i in range(self.n_entities):
            eid = f"E{i}"
            self.truth[eid] = {
                "mass": float(self.rng.randint(1, 5)),
                "charge": float(self.rng.choice([-1, 0, 1])),
                "hue": float(self.rng.randint(0, 3)),
            }
        self.step = 0

    def observe(self, entity: str, prop: str) -> dict[str, Any]:
        self.step += 1
        return {
            "entity_token": entity,
            "property_token": prop,
            "value": self.truth[entity][prop],
            "step": self.step,
        }

    def intervene_set(self, entity: str, prop: str, value: float) -> dict[str, Any]:
        """Permitted intervention: set one property of one entity."""
        before = dict(self.truth[entity])
        self.truth[entity][prop] = float(value)
        after = dict(self.truth[entity])
        self.step += 1
        return {
            "action": "set",
            "entity": entity,
            "property": prop,
            "before": before,
            "after": after,
            "step": self.step,
        }

    def holdout_pairs(self, n: int = 8) -> list[tuple[str, str, float]]:
        pairs = []
        ents = list(self.truth)
        props = list(PROPERTIES)
        for _ in range(n):
            e = self.rng.choice(ents)
            p = self.rng.choice(props)
            pairs.append((e, p, self.truth[e][p]))
        return pairs

    def unfamiliar_combo(self) -> tuple[str, str, float]:
        e = self.rng.choice(list(self.truth))
        p = self.rng.choice(list(PROPERTIES))
        return e, p, self.truth[e][p]
