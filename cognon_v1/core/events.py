"""Unified Genesis interaction events and responses.

Event contract (§2.1):
  Event(id, time, modality, payload_ref, source, provenance, context, supersedes_id)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import time
import uuid


MODALITIES = {
    "TEXT",
    "SPEECH",
    "VISION",
    "VIDEO",
    "AUDIO",
    "DOCUMENT",
    "ACTION_OUTCOME",
    "CORRECTION",
}


@dataclass(frozen=True)
class GenesisEvent:
    event_id: str
    modality: str
    timestamp_ms: int
    session_id: str
    source_id: str
    payload: dict
    provenance: dict
    confidence: float | None = None
    context: dict = field(default_factory=dict)
    supersedes_id: str | None = None
    payload_ref: str | None = None  # pointer to raw blob when payload is large

    # Aliases matching the architectural contract names
    @property
    def id(self) -> str:
        return self.event_id

    @property
    def time(self) -> int:
        return self.timestamp_ms

    @property
    def source(self) -> str:
        return self.source_id

    def validate(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"unsupported modality {self.modality}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["id"] = self.event_id
        d["time"] = self.timestamp_ms
        d["source"] = self.source_id
        return d


@dataclass
class GenesisResponse:
    response_id: str
    text: str
    referenced_concepts: list = field(default_factory=list)
    evidence_ids: list = field(default_factory=list)
    cognon_ids: list = field(default_factory=list)
    uncertainty: str = ""
    proposed_actions: list = field(default_factory=list)
    prediction_id: str | None = None
    derivation: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_event(
    *,
    modality: str,
    session_id: str,
    source_id: str,
    payload: dict,
    provenance: dict | None = None,
    confidence: float | None = None,
    context: dict | None = None,
    supersedes_id: str | None = None,
    payload_ref: str | None = None,
) -> GenesisEvent:
    ev = GenesisEvent(
        event_id=str(uuid.uuid4()),
        modality=modality,
        timestamp_ms=int(time.time() * 1000),
        session_id=session_id,
        source_id=source_id,
        payload=dict(payload),
        provenance=dict(provenance or {}),
        confidence=confidence,
        context=dict(context or {}),
        supersedes_id=supersedes_id,
        payload_ref=payload_ref,
    )
    ev.validate()
    return ev


def make_response(
    text: str,
    *,
    referenced_concepts: list | None = None,
    evidence_ids: list | None = None,
    cognon_ids: list | None = None,
    uncertainty: str = "",
    proposed_actions: list | None = None,
    prediction_id: str | None = None,
    derivation: dict | None = None,
) -> GenesisResponse:
    return GenesisResponse(
        response_id=str(uuid.uuid4()),
        text=text,
        referenced_concepts=list(referenced_concepts or []),
        evidence_ids=list(evidence_ids or []),
        cognon_ids=list(cognon_ids or []),
        uncertainty=uncertainty,
        proposed_actions=list(proposed_actions or []),
        prediction_id=prediction_id,
        derivation=dict(derivation or {}),
    )
