"""Universal sensory observation format (Mission 2 Phase 5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import hashlib
import time
import uuid


MODALITIES = {
    "TEXT",
    "IMAGE",
    "VIDEO_FRAME",
    "AUDIO",
    "ENVIRONMENT_STATE",
    "ACTION_OUTCOME",
}


@dataclass(frozen=True)
class SensoryObservation:
    observation_id: str
    modality: str
    timestamp: float
    source_id: str
    sequence_number: int
    payload_reference: str
    numeric_shape: tuple
    context_id: str
    acquisition_method: str
    preprocessing_version: str
    provenance: dict

    def validate(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"unsupported modality {self.modality}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["numeric_shape"] = list(self.numeric_shape)
        return d


def make_sensory(
    *,
    modality: str,
    source_id: str,
    sequence_number: int,
    payload_reference: str,
    numeric_shape: tuple,
    context_id: str = "default",
    acquisition_method: str = "founder",
    preprocessing_version: str = "v1",
    provenance: dict | None = None,
) -> SensoryObservation:
    obs = SensoryObservation(
        observation_id=str(uuid.uuid4()),
        modality=modality,
        timestamp=time.time(),
        source_id=source_id,
        sequence_number=int(sequence_number),
        payload_reference=payload_reference,
        numeric_shape=tuple(numeric_shape),
        context_id=context_id,
        acquisition_method=acquisition_method,
        preprocessing_version=preprocessing_version,
        provenance=dict(provenance or {}),
    )
    obs.validate()
    return obs


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
