"""Learnable temporal gesture comparison (DTW) — Mission 3.

Supplied comparison infrastructure. Labels come from evidence, not hard-coded
gesture identities inside the distance routine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import math
import uuid


def _euclid(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(n)))


def dtw_distance(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
) -> tuple[float, int]:
    """Bounded DTW; returns (normalized_distance, alignment_length)."""
    if not x or not y:
        return float("inf"), 0
    n, m = len(x), len(y)
    # Cap sequence length to keep memory bounded
    if n > 64:
        x = x[:: max(1, n // 64)]
        n = len(x)
    if m > 64:
        y = y[:: max(1, m // 64)]
        m = len(y)
    INF = 1e18
    prev = [INF] * (m + 1)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = [INF] * (m + 1)
        for j in range(1, m + 1):
            cost = _euclid(x[i - 1], y[j - 1])
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    dist = prev[m]
    align = n + m
    return dist / max(align, 1), align


def normalize_landmarks(
    landmarks: Sequence[Sequence[float]],
    wrist: Sequence[float],
    scale: float,
) -> list[list[float]]:
    """relative_i = (p_i - wrist) / hand_scale"""
    s = scale if scale and scale > 1e-9 else 1.0
    wx, wy = float(wrist[0]), float(wrist[1])
    out = []
    for p in landmarks:
        out.append([(float(p[0]) - wx) / s, (float(p[1]) - wy) / s])
    return out


@dataclass
class GestureExample:
    example_id: str
    label: str
    features: list[list[float]]  # temporal sequence of feature vectors
    positive: bool = True


@dataclass
class GestureLibrary:
    """In-memory + serializable gesture evidence store."""

    examples: list[GestureExample] = field(default_factory=list)
    accept_threshold: float = 0.35
    reject_threshold: float = 0.55

    def add(self, label: str, features: Sequence[Sequence[float]], *, positive: bool = True) -> str:
        eid = "gex_" + str(uuid.uuid4())[:8]
        self.examples.append(
            GestureExample(
                example_id=eid,
                label=label,
                features=[list(map(float, row)) for row in features],
                positive=positive,
            )
        )
        return eid

    def classify(self, query: Sequence[Sequence[float]]) -> dict:
        """Nearest positive exemplar by DTW; reject if far or nearer to negatives."""
        if not query:
            return {"label": None, "distance": None, "status": "empty"}
        best_pos = (None, float("inf"), None)
        best_neg = float("inf")
        for ex in self.examples:
            d, _ = dtw_distance(query, ex.features)
            if ex.positive:
                if d < best_pos[1]:
                    best_pos = (ex.label, d, ex.example_id)
            else:
                best_neg = min(best_neg, d)
        label, dist, eid = best_pos
        if label is None:
            return {"label": None, "distance": None, "status": "no_examples"}
        if dist > self.reject_threshold:
            return {
                "label": None,
                "distance": dist,
                "status": "rejected",
                "nearest": label,
                "evidence_id": eid,
            }
        if dist <= self.accept_threshold and dist <= best_neg:
            return {
                "label": label,
                "distance": dist,
                "status": "recognized",
                "evidence_id": eid,
            }
        return {
            "label": None,
            "distance": dist,
            "status": "uncertain",
            "nearest": label,
            "evidence_id": eid,
            "uncertainty": "between_thresholds",
        }

    def to_dict(self) -> dict:
        return {
            "accept_threshold": self.accept_threshold,
            "reject_threshold": self.reject_threshold,
            "examples": [
                {
                    "example_id": e.example_id,
                    "label": e.label,
                    "features": e.features,
                    "positive": e.positive,
                }
                for e in self.examples
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GestureLibrary":
        lib = cls(
            accept_threshold=float(d.get("accept_threshold", 0.35)),
            reject_threshold=float(d.get("reject_threshold", 0.55)),
        )
        for e in d.get("examples") or []:
            lib.examples.append(
                GestureExample(
                    example_id=e["example_id"],
                    label=e["label"],
                    features=e["features"],
                    positive=bool(e.get("positive", True)),
                )
            )
        return lib


@dataclass
class GestureEpisodeTracker:
    """Emit one conversational event per recognized episode, not per frame."""

    state: str = "IDLE"  # IDLE | START | ONGOING | END
    current_label: str | None = None
    frames_without: int = 0
    end_after_quiet_frames: int = 5

    def update(self, recognition: dict) -> dict | None:
        """Returns an episode event dict once (START), else None for ONGOING/quiet."""
        label = recognition.get("label")
        status = recognition.get("status")
        if status == "recognized" and label:
            if self.state == "IDLE" or self.current_label != label:
                self.state = "START"
                self.current_label = label
                self.frames_without = 0
                return {
                    "kind": "gesture_episode",
                    "phase": "START",
                    "label": label,
                    "distance": recognition.get("distance"),
                    "confidence": 1.0 - float(recognition.get("distance") or 0),
                }
            self.state = "ONGOING"
            self.frames_without = 0
            return None
        # quiet / rejected
        if self.state in ("START", "ONGOING"):
            self.frames_without += 1
            if self.frames_without >= self.end_after_quiet_frames:
                ended = {
                    "kind": "gesture_episode",
                    "phase": "END",
                    "label": self.current_label,
                }
                self.state = "IDLE"
                self.current_label = None
                self.frames_without = 0
                return ended
        return None
