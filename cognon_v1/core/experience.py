"""Immutable experience records for the general mind."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import time
import uuid


MODALITIES = {
    "TEXT",
    "IMAGE",
    "VIDEO",
    "AUDIO",
    "ENVIRONMENT_STATE",
    "ACTION_OUTCOME",
    "STATEMENT",
}


@dataclass(frozen=True)
class Experience:
    experience_id: str
    observation_before: dict
    action_or_event: dict
    observation_after: dict
    time_ms: int
    context: dict
    source: str
    modality: str
    uncertainty: str
    epistemic: str  # observed_physical | user_supplied | source_reported | hypothetical

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Experience":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def make_experience(
    *,
    before: dict,
    action: dict,
    after: dict,
    source: str = "env",
    modality: str = "ENVIRONMENT_STATE",
    context: dict | None = None,
    uncertainty: str = "",
    epistemic: str = "observed_physical",
) -> Experience:
    if modality not in MODALITIES:
        raise ValueError(modality)
    return Experience(
        experience_id=str(uuid.uuid4()),
        observation_before=dict(before),
        action_or_event=dict(action),
        observation_after=dict(after),
        time_ms=int(time.time() * 1000),
        context=dict(context or {}),
        source=source,
        modality=modality,
        uncertainty=uncertainty,
        epistemic=epistemic,
    )


@dataclass
class PredictionRecord:
    prediction_id: str
    cognon_ids: list[str]
    expression: dict | None
    predicted: Any
    model_version: str
    committed_ms: int
    outcome: Any = None
    outcome_ms: int | None = None
    residual: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
