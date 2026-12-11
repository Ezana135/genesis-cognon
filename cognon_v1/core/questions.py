"""Unresolved-question register (Mission 2 Phase 12) — non-aversive exploration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import uuid


@dataclass
class UnresolvedQuestion:
    id: str
    question: str
    relevant_knowledge: list[str] = field(default_factory=list)
    unresolved_relationship: str = ""
    available_evidence: list[str] = field(default_factory=list)
    possible_explanations: list[str] = field(default_factory=list)
    permitted_investigations: list[str] = field(default_factory=list)
    estimated_cost: float = 1.0
    resolution_status: str = "open"  # open | resolved | limited
    source_event: str = ""


class QuestionRegister:
    def __init__(self) -> None:
        self.items: dict[str, UnresolvedQuestion] = {}

    def add_from_event(self, event: dict[str, Any]) -> UnresolvedQuestion | None:
        """Only create entries from real runtime events."""
        kind = event.get("kind")
        if kind == "underdetermined":
            q = UnresolvedQuestion(
                id=str(uuid.uuid4()),
                question=f"What determines outputs for {event.get('domain')} given {event.get('action')}?",
                unresolved_relationship="prediction underdetermined",
                available_evidence=list(event.get("evidence") or []),
                permitted_investigations=["select_informative_action", "expand_observations"],
                source_event=kind,
            )
        elif kind == "contradiction":
            q = UnresolvedQuestion(
                id=str(uuid.uuid4()),
                question=f"Which hypothesis family explains contradicted channel {event.get('channel')}?",
                unresolved_relationship="model contradiction",
                available_evidence=list(event.get("evidence") or []),
                permitted_investigations=["raise_degree", "reprocess_evidence"],
                source_event=kind,
            )
        elif kind == "user_question":
            q = UnresolvedQuestion(
                id=str(uuid.uuid4()),
                question=str(event.get("text") or ""),
                unresolved_relationship="user ask exceeds understanding",
                permitted_investigations=["research_broker", "ask_founder"],
                source_event=kind,
            )
        else:
            return None
        self.items[q.id] = q
        return q

    def select(self) -> UnresolvedQuestion | None:
        for q in self.items.values():
            if q.resolution_status == "open":
                return q
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        return [asdict(q) for q in self.items.values()]
