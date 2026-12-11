"""Shared, durable cognitive operations for the application and supervised learning.

State identifiers describe actual acquired contents, not counts of graph nodes.
The public solve path never substitutes a different task's latest numeric rule.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from importlib import metadata
from pathlib import Path
from typing import Any
import copy
import hashlib
import json
import platform
import time
import uuid

from .events import GenesisEvent, make_event
from .experience import PredictionRecord
from .expr_search import numeric

KIND_OBSERVATION = "observation"
KIND_USER_STATEMENT = "user_statement"
KIND_RETRIEVED_CLAIM = "retrieved_claim"
KIND_HYPOTHESIS = "hypothesis"
KIND_SIMULATED = "simulated_outcome"
EVIDENCE_KINDS = {KIND_OBSERVATION, KIND_USER_STATEMENT, KIND_RETRIEVED_CLAIM, KIND_HYPOTHESIS, KIND_SIMULATED}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def engine_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    paths = [root / "app.py"]
    for directory in ("core", "language", "perception", "environments"):
        paths.extend(sorted((root / directory).glob("*.py")))
    files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    dependencies = {}
    for name in ("numpy", "Pillow"):
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = "not_installed"
    return {"files": files, "python": platform.python_version(), "dependencies": dependencies}


@dataclass
class SolveResult:
    status: str
    result: Any = None
    alternatives: list = field(default_factory=list)
    derivation: dict = field(default_factory=dict)
    uncertainty: str = ""
    cognon_ids: list = field(default_factory=list)
    evidence_ids: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CognitiveOps:
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.evidence: dict[str, dict] = {}
        self.traces: list[dict] = self.runtime.store.list_traces(100)
        self.engine_manifest = engine_manifest()
        self._engine_revision = "E:" + _digest(self.engine_manifest)

    @property
    def mind(self):
        return self.runtime.mind

    @property
    def interact(self):
        return self.runtime.interact

    @property
    def store(self):
        return self.runtime.concepts

    def learner_revision(self) -> str:
        # No activity counters, chat turns, timestamps from querying, or pending
        # predictions: merely asking a question is not evidence of learning.
        if hasattr(self.mind, "state_digest"):
            mind_state = self.mind.state_digest()
        else:
            mind_state = {
                "cognons": [c.to_dict() for c in self.mind.cognons.values()],
                "library": self.mind.snapshot().get("library", []),
            }
        conn = self.runtime.store.conn
        learned_language = {}
        for table in ("language_examples", "language_constructions", "language_numeric_examples", "language_numeric_bindings"):
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                learned_language[table] = conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
        return "L:" + _digest({
            "mind": mind_state,
            "concepts": self.store.snapshot(),
            "language": learned_language,
            "gestures": self.runtime.store.get_meta("gesture_library"),
            "objects": self.runtime.store.get_meta("object_library"),
            "images": self.runtime.store.get_meta("image_library"),
            "legacy_observations": self.runtime.store.observation_count(),
        })

    def record_trace(self, trace: dict[str, Any]) -> None:
        record = {"engine_revision": self._engine_revision, **trace}
        self.runtime.store.save_trace(record)
        self.traces.append(record)
        self.traces = self.traces[-100:]

    def ingest(self, event: GenesisEvent | dict, *, kind: str | None = None) -> str:
        if isinstance(event, dict):
            source = event.get("source_id") or event.get("source") or "user"
            created = make_event(
                modality=event.get("modality") or "TEXT",
                session_id=event.get("session_id") or "default", source_id=source,
                payload=event.get("payload") or {}, provenance=event.get("provenance"),
                confidence=event.get("confidence"), context=event.get("context"),
                supersedes_id=event.get("supersedes_id"), payload_ref=event.get("payload_ref"),
            )
            event = GenesisEvent(**{
                **asdict(created), "event_id": event.get("event_id") or event.get("id") or created.event_id,
                "timestamp_ms": event.get("timestamp_ms", event.get("time", created.timestamp_ms)),
            })
        event.validate()
        if kind is None:
            kind = event.provenance.get("kind") or (
                KIND_OBSERVATION if event.modality in {"VISION", "VIDEO", "AUDIO", "ACTION_OUTCOME"}
                else KIND_USER_STATEMENT
            )
        if kind not in EVIDENCE_KINDS:
            raise ValueError("unsupported evidence kind")
        record = {"evidence_id": event.event_id, "kind": kind, "event": event.to_dict(),
                  "ingested_ms": int(time.time() * 1000), "supersedes_id": event.supersedes_id}
        self.runtime.store.save_evidence(record)
        self.evidence[event.event_id] = record
        while len(self.evidence) > 200:
            self.evidence.pop(next(iter(self.evidence)))
        return event.event_id

    def interpret(self, evidence_id: str) -> list[dict]:
        rec = self.runtime.store.get_evidence(evidence_id)
        if rec is None:
            return [{"status": "missing_evidence", "evidence_id": evidence_id}]
        event = rec["event"]
        text = str(event.get("payload", {}).get("text") or "")
        if hasattr(self.interact, "interpret"):
            return [{**c, "evidence_id": evidence_id} for c in self.interact.interpret(
                text, session_id=event.get("session_id", "default"), source_id=event.get("source_id", "user"))]
        from .semantic import parse_semantic
        op = parse_semantic(text)
        return [{"kind": op.kind, "relation": op.relation, "subject": op.subject,
                 "object": op.obj, "extra": op.extra, "evidence_id": evidence_id,
                 "origin": "supplied_grammar"}]

    def solve(self, problem: dict, *, learner_revision: str | None = None, budget: float = 8.0) -> SolveResult:
        if not isinstance(problem, dict):
            raise ValueError("problem must be an object")
        if not 0 < float(budget) <= self.runtime.resources.max_action_s:
            raise ValueError("solve budget exceeds the per-action bound")
        revision = self.learner_revision()
        if learner_revision is not None and learner_revision != revision:
            return SolveResult(status="stale_state", uncertainty="learner_revision_changed")
        if self.runtime.paused or not self.runtime.resources.check(label="solve"):
            return SolveResult(status="stopped", uncertainty=self.runtime.resources.stop_reason or "paused")
        start = time.monotonic()
        kind = problem.get("kind", "numeric_predict")
        trace = {"learner_revision": revision, "engine_revision": self._engine_revision,
                 "problem_kind": kind, "budget_seconds": float(budget)}
        if kind == "numeric_predict":
            env = dict(problem.get("env") or {})
            if "x" in problem:
                env[problem.get("xname") or "v"] = problem["x"]
            if not env:
                raise ValueError("provide env or x")
            for key, value in env.items():
                try:
                    env[key] = numeric(value)
                except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                    raise ValueError("numeric inputs must be finite numbers or rational strings") from None
            requested = problem.get("cognon_id")
            candidates = []
            for c in self.mind.cognons.values():
                if c.status != "active" or (requested and c.id != requested):
                    continue
                if not all(p.name in env for p in c.typed_inputs):
                    continue
                scope = c.applicability or {}
                if problem.get("domain_id") and scope.get("domain_id") != problem["domain_id"]:
                    continue
                required_context = c.context_condition or scope.get("context") or {}
                if any((problem.get("context") or {}).get(k) != v for k, v in required_context.items()):
                    continue
                candidates.append(c)
            if not candidates:
                result = SolveResult(status="unknown", uncertainty="no_applicable_learned_program")
            elif len(candidates) > 1:
                result = SolveResult(status="ambiguous", uncertainty="choose_a_learned_rule_or_domain",
                    alternatives=[{"cognon_id": c.id, "applicability": c.applicability} for c in candidates[:50]])
            else:
                c = candidates[0]
                if hasattr(self.mind, "prediction_details"):
                    details = self.mind.prediction_details(c.id, env)
                    value = details.get("value", details.get("predicted"))
                    uncertain = details.get("status") in {"unknown", "ambiguous", "error"}
                else:
                    value, details, uncertain = self.mind.predict_value(c.id, env), {}, False
                result = SolveResult(status=details.get("status", "unknown") if uncertain else "ok",
                    result=value, alternatives=details.get("alternatives", []),
                    cognon_ids=[c.id], evidence_ids=list(c.supporting_evidence),
                    uncertainty=details.get("uncertainty", "conditional_on_learned_model"),
                    derivation={"path": "acquired_program", "cognon_id": c.id, "cognon_version": c.version,
                        "expression": c.expression, "bindings": env, "dependencies": list(c.dependencies),
                        "execution": details})
        elif kind == "relation_query":
            from .semantic import SemanticOp
            relation = str(problem.get("relation") or "")
            supported = {"IS_A", "HAS_PROPERTY", "LOCATED_IN", "OWNED_BY", "USED_FOR", "CAN", "BEFORE", "PART_OF", "SAME_AS", "REQUIRES", "ENABLES", "CAUSES", "DESCRIBE"}
            if relation not in supported:
                raise ValueError("unsupported relation query")
            ev = make_event(modality="TEXT", session_id="structured_query", source_id="api",
                            payload={"problem": problem})
            eid = self.ingest(ev)
            if relation == "DESCRIBE":
                response = self.interact._query(SemanticOp("query", relation, problem.get("subject")), eid)
            else:
                response = self.interact.query_relation(problem.get("subject"), relation,
                    problem.get("object", problem.get("obj")), evidence_id=eid)
            missing = response.uncertainty in {"unknown", "missing", "missing_evidence", "unsupported_inference", "unparsed", "unsupported_query"}
            result = SolveResult(status="unknown" if missing else ("conflict" if response.uncertainty == "conflict" else "ok"), result=response.text,
                uncertainty=response.uncertainty, evidence_ids=response.evidence_ids,
                cognon_ids=response.cognon_ids, derivation={"path": "acquired_relations", **response.derivation})
        else:
            result = SolveResult(status="unknown", uncertainty=f"unsupported_problem_kind:{kind}")
        result.derivation = {**trace, **result.derivation, "elapsed_ms": round((time.monotonic() - start) * 1000, 3)}
        self.record_trace({"op": "solve", **result.derivation, "status": result.status,
                           "result": result.result, "evidence_ids": result.evidence_ids,
                           "cognon_ids": result.cognon_ids})
        return result

    def commit_prediction(self, problem: dict, result: SolveResult | dict, *, trace: dict | None = None) -> str:
        data = result.to_dict() if isinstance(result, SolveResult) else dict(result)
        if data.get("status") != "ok":
            raise ValueError("only a resolved result can be committed")
        revision = data.get("derivation", {}).get("learner_revision") or self.learner_revision()
        if revision != self.learner_revision():
            raise ValueError("learner changed after solving; solve again before committing")
        # Save the exact output that was returned, never silently re-evaluate a
        # different program or choose a newer rule during prediction commitment.
        rec = PredictionRecord(prediction_id=str(uuid.uuid4()),
            cognon_ids=list(data.get("cognon_ids") or []),
            expression=data.get("derivation", {}).get("expression"),
            predicted=data.get("result"), model_version=revision,
            committed_ms=int(time.time() * 1000))
        if not hasattr(self.mind, "persist_prediction"):
            raise RuntimeError("durable prediction storage is unavailable")
        old_traces = list(self.traces)
        try:
            with self.runtime.store.transaction():
                self.mind.persist_prediction(rec)
                self.record_trace({"op": "commit_prediction", "prediction_id": rec.prediction_id,
                    "problem": problem, "prediction": rec.to_dict(), "learner_revision": revision,
                    "source_trace": trace or {}, "derivation": data.get("derivation", {})})
        except Exception:
            self.mind.predictions.pop(rec.prediction_id, None)
            self.traces = old_traces
            raise
        self.mind.predictions[rec.prediction_id] = rec
        return rec.prediction_id

    def observe_outcome(self, prediction_id: str, event: GenesisEvent | dict | Any) -> dict:
        rec = self.mind.predictions.get(prediction_id)
        if rec is None:
            raise ValueError(f"unknown prediction_id {prediction_id}")
        if rec.outcome_ms is not None:
            raise ValueError(f"double reveal rejected for prediction_id {prediction_id}")
        if isinstance(event, GenesisEvent):
            outcome = event.payload.get("outcome", event.payload.get("y", event.payload.get("text")))
        elif isinstance(event, dict) and ("outcome" in event or "y" in event):
            outcome = event.get("outcome", event.get("y"))
        else:
            outcome = event
        if isinstance(rec.predicted, (int, float, Fraction)):
            numeric(outcome)  # bound compact exponents before any Fraction allocation
        if not isinstance(event, GenesisEvent):
            event = make_event(modality="ACTION_OUTCOME", session_id="outcomes", source_id="outcome_provider",
                payload={"prediction_id": prediction_id, "outcome": outcome}, provenance={"kind": KIND_USER_STATEMENT})
        if event.payload.get("prediction_id", prediction_id) != prediction_id:
            raise ValueError("outcome references a different prediction")
        old_prediction = copy.deepcopy(rec)
        old_cognons = {cid: copy.deepcopy(self.mind.cognons[cid]) for cid in rec.cognon_ids if cid in self.mind.cognons}
        old_events, old_traces, old_evidence = list(self.mind.events), list(self.traces), dict(self.evidence)
        old_pending = dict(self.interact._numeric_pending)
        try:
            with self.runtime.store.transaction():
                evidence_id = self.ingest(event)
                delta = self.mind.observe_outcome(prediction_id, outcome)
                self.runtime.store.conn.execute("DELETE FROM language_numeric_pending WHERE prediction_id=?", (prediction_id,))
                self.interact._numeric_pending = {k: v for k, v in self.interact._numeric_pending.items() if v != prediction_id}
                delta["outcome_evidence_id"] = evidence_id
                self.record_trace({"op": "observe_outcome", "learner_revision": self.learner_revision(), **delta})
        except Exception:
            self.mind.predictions[prediction_id] = old_prediction
            self.mind.cognons.update(old_cognons)
            self.mind.events, self.traces, self.evidence = old_events, old_traces, old_evidence
            self.interact._numeric_pending = old_pending
            raise
        return delta

    def research(self, query: str, *, allow_network: bool = False, session_id: str = "conversation") -> dict:
        """Read a user-requested source inside the current conversation turn.

        The source gets its own immutable evidence ID; it does not recursively
        create another conversation turn or execute extracted prose.
        """
        from .research_broker import ResearchBroker
        result = ResearchBroker(self.runtime.resources, allow_network=allow_network).retrieve(query)
        if result.get("status") != "ok" or not result.get("record"):
            return result
        event = self.runtime.source_event(result, session_id)
        old_evidence = dict(self.evidence)
        try:
            with self.runtime.store.transaction():
                self.ingest(event)
                response = self.runtime.remember_source(event, result)
        except Exception:
            self.evidence = old_evidence
            raise
        return {**result, "evidence_id": event.event_id, "response": response.to_dict()}

    def teach(self, utterance: str, *, confirmed_meaning: dict | None = None, session_id: str = "ops") -> dict:
        turn = self.runtime.handle_interaction(utterance, session_id=session_id, source_id="teacher",
            confirmed_meaning=confirmed_meaning)
        eid = turn["event"]["event_id"]
        return {**turn, "evidence_id": eid, "interpretations": self.interpret(eid)}
