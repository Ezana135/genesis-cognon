"""Candidate shared-factor discovery from change patterns.

Correlation ≠ same physical object. Interventions distinguish coupled vs identical.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence
import itertools


@dataclass
class FactorHypothesis:
    factor_id: str
    variable_ids: list[str]
    signature: tuple
    support: int
    status: str  # candidate | supported | split | rejected
    notes: str = ""


def xor_delta(before: Sequence[int], after: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(a) ^ int(b) for a, b in zip(before, after))


def numeric_delta(before: Sequence[float], after: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(a) - float(b) for a, b in zip(after, before))


def column_signatures(
    change_rows: Sequence[Sequence[int]],
) -> dict[tuple, list[int]]:
    """Map identical column change patterns → variable indices (shared-factor candidates)."""
    if not change_rows:
        return {}
    n_vars = len(change_rows[0])
    cols = {
        j: tuple(int(row[j]) for row in change_rows) for j in range(n_vars)
    }
    groups: dict[tuple, list[int]] = defaultdict(list)
    for j, sig in cols.items():
        if any(sig):  # ignore always-zero
            groups[sig].append(j)
    return dict(groups)


def propose_factors(
    change_rows: Sequence[Sequence[int]],
    var_names: Sequence[str] | None = None,
) -> list[FactorHypothesis]:
    names = list(var_names) if var_names else [f"v{i}" for i in range(len(change_rows[0]))]
    groups = column_signatures(change_rows)
    out = []
    for i, (sig, idxs) in enumerate(groups.items()):
        out.append(
            FactorHypothesis(
                factor_id=f"Fct{i}",
                variable_ids=[names[j] for j in idxs],
                signature=sig,
                support=sum(1 for x in sig if x),
                status="candidate" if len(idxs) > 1 else "supported",
                notes="identical change columns — possibly one entity or coupled entities",
            )
        )
    return out


def intervene_split(
    hypothesis: FactorHypothesis,
    intervention_deltas: dict[str, Sequence[int]],
) -> FactorHypothesis:
    """If an intervention moves subset independently, split/reject coupling."""
    moved = [v for v in hypothesis.variable_ids if any(intervention_deltas.get(v) or [0])]
    if 0 < len(moved) < len(hypothesis.variable_ids):
        hypothesis.status = "split"
        hypothesis.notes = (
            f"intervention moved {moved} independently of "
            f"{[v for v in hypothesis.variable_ids if v not in moved]}"
        )
    elif len(moved) == len(hypothesis.variable_ids):
        hypothesis.status = "supported"
        hypothesis.notes = "intervention moved all together — still compatible with one entity"
    return hypothesis


@dataclass
class EntityPropertyModel:
    """Acquired entities with independently varying properties."""

    entities: dict[str, dict[str, Any]] = field(default_factory=dict)
    properties: set[str] = field(default_factory=set)
    evidence: list[str] = field(default_factory=list)

    def observe_assignment(self, entity: str, prop: str, value: Any, evidence_id: str) -> None:
        self.entities.setdefault(entity, {})[prop] = value
        self.properties.add(prop)
        self.evidence.append(evidence_id)

    def predict(self, entity: str, prop: str) -> Any | None:
        return self.entities.get(entity, {}).get(prop)

    def transfer_property(self, prop: str) -> list[str]:
        """Entities known to possess this property key."""
        return [e for e, props in self.entities.items() if prop in props]
