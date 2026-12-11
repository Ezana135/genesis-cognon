"""Observation schema for Cognon V1 learning events."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence
import uuid


SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Observation:
    """One transition observation O = (x, a, y)."""

    id: str
    domain_id: str
    sequence_number: int
    state_before: tuple
    action: tuple
    state_after: tuple
    source: str
    timestamp: str
    schema_version: int = SCHEMA_VERSION

    def validate(self, state_len: int | None = None, action_len: int | None = None) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        if state_len is not None:
            if len(self.state_before) != state_len or len(self.state_after) != state_len:
                raise ValueError("state length mismatch")
        if action_len is not None and len(self.action) != action_len:
            raise ValueError("action length mismatch")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Observation":
        return cls(
            id=str(data["id"]),
            domain_id=str(data["domain_id"]),
            sequence_number=int(data["sequence_number"]),
            state_before=tuple(data["state_before"]),
            action=tuple(data["action"]),
            state_after=tuple(data["state_after"]),
            source=str(data.get("source") or "unknown"),
            timestamp=str(data.get("timestamp") or _now_iso()),
            schema_version=int(data.get("schema_version") or SCHEMA_VERSION),
        )


def make_observation(
    *,
    domain_id: str,
    sequence_number: int,
    state_before: Sequence,
    action: Sequence,
    state_after: Sequence,
    source: str = "experiment",
    observation_id: str | None = None,
) -> Observation:
    return Observation(
        id=observation_id or str(uuid.uuid4()),
        domain_id=domain_id,
        sequence_number=int(sequence_number),
        state_before=tuple(state_before),
        action=tuple(action),
        state_after=tuple(state_after),
        source=source,
        timestamp=_now_iso(),
        schema_version=SCHEMA_VERSION,
    )


@dataclass
class PredictionRecord:
    id: str
    observation_id: str | None
    domain_id: str
    state_before: tuple
    action: tuple
    status: str
    predicted_after: tuple | None
    predicted_delta: tuple | None
    unresolved_features: int | None
    evidence_ids: tuple[str, ...]
    model_degree: int | None
    notes: str = ""
    timestamp: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
