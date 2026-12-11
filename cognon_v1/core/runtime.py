"""Exact event loop for Cognon V1 — predictions precede learning."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .abstraction import FunctionLibrary, StructureManager, FunctionDef, FunctionBinding
from .algebra import BasisRow
from .cognon import Cognon, extract_cognons, ast_to_string
from .graph import CognonGraph, Connection
from .learner import LearningKernel
from .observation import Observation, make_observation
from .persistence import Store
from .concepts import ConceptStore
from .events import GenesisEvent, make_event, make_response
from .interact import InteractionEngine
from .gesture import GestureLibrary, GestureEpisodeTracker
from .objects import ObjectLibrary
from .mind import Mind
from .predict import predict_hybrid
from .resources import ResourceSupervisor
from .cognitive_ops import CognitiveOps
from ..perception.images import ImageLibrary, decode_observation, MIME_FORMATS, MAX_IMAGE_BYTES


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CognonRuntime:
    def __init__(self, db_path: str | Path, *, state_dim: int = 6, action_dim: int = 2) -> None:
        self.store = Store(db_path)
        self.kernel = LearningKernel(state_dim=state_dim, action_dim=action_dim)
        self.graph = CognonGraph()
        self.library = FunctionLibrary()
        self.structure = StructureManager(self.graph, self.library)
        self.resources = ResourceSupervisor()
        self.concepts = ConceptStore(self.store.conn)
        self.mind = Mind(self.store.conn)  # primary cognitive fabric — not fixed 6-input
        self.interact = InteractionEngine(self.concepts, mind=self.mind)
        self.ops = CognitiveOps(self)  # shared ingest/solve/commit/observe/teach
        self.interact.ops = self.ops
        self.gestures = GestureLibrary()
        self.gesture_episodes = GestureEpisodeTracker()
        self.objects = ObjectLibrary()
        self.images = ImageLibrary()
        self.activity = {"state": "idle", "operation": None}
        self.seq = 0
        self.paused = False
        self.predict_mode = "cognon_then_solver"
        self.cognon_units_mode = False  # every map unit is a GeneralCognon
        self.pending_predictions: dict[str, dict[str, Any]] = {}
        self.last_events: list[dict[str, Any]] = []
        self.last_report: dict[str, Any] = {}
        self.chat_history: list[dict[str, Any]] = []
        self._restore()
        self.store.import_legacy_turns()
        self.chat_history = self.store.list_turns()
        from .substrate import ensure_core_substrate
        ensure_core_substrate(self.concepts)

    def _persist_gestures(self) -> None:
        self.store.set_meta("gesture_library", json.dumps(self.gestures.to_dict()))

    def _persist_objects(self) -> None:
        self.store.set_meta("object_library", json.dumps(self.objects.to_dict()))

    def _restore(self) -> None:
        self.kernel = LearningKernel(state_dim=self.kernel.state_dim, action_dim=self.kernel.action_dim)
        self.graph = CognonGraph()
        self.library = FunctionLibrary()
        self.structure = StructureManager(self.graph, self.library)
        self.gestures = GestureLibrary()
        self.gesture_episodes = GestureEpisodeTracker()
        self.objects = ObjectLibrary()
        self.seq = 0
        self.pending_predictions = self.store.pending_predictions()
        raw_images = self.store.get_meta("image_library")
        self.images = ImageLibrary(json.loads(raw_images)) if raw_images else ImageLibrary()
        raw_g = self.store.get_meta("gesture_library")
        if raw_g:
            try:
                self.gestures = GestureLibrary.from_dict(json.loads(raw_g))
            except Exception:
                self.gestures = GestureLibrary()
        raw_o = self.store.get_meta("object_library")
        if raw_o:
            try:
                self.objects = ObjectLibrary.from_dict(json.loads(raw_o))
            except Exception:
                self.objects = ObjectLibrary()
        # Load cognons / connections
        for raw in self.store.load_cognons():
            c = Cognon.from_dict(raw)
            self.graph.add_cognon(c)
            # keep id counter ahead
            if c.id.startswith("C") and c.id[1:].isdigit():
                self.structure._next_cognon = max(
                    self.structure._next_cognon, int(c.id[1:]) + 1
                )
        for raw in self.store.load_connections():
            self.graph.connections.append(Connection(**raw))
        for (payload,) in self.store.conn.execute("SELECT payload FROM function_library"):
            f = FunctionDef(**json.loads(payload))
            self.library.functions[f.id] = f
            if f.id.startswith("F") and f.id[1:].isdigit():
                self.library._next = max(self.library._next, int(f.id[1:]) + 1)
        for (payload,) in self.store.conn.execute("SELECT payload FROM function_bindings ORDER BY rowid"):
            self.library.bindings.append(FunctionBinding(**json.loads(payload)))

        # Restore constraint bases
        for item in self.store.load_constraint_bases():
            domain = item["domain_id"]
            degree = int(item["degree"])
            field = item["field"]
            payload = item["payload"]
            if field == "gf2":
                fam = self.kernel._gf2_family(domain, degree)
                fam.conflict_mask = int(item["conflict_mask"])
                fam.basis = {
                    int(p): BasisRow.from_dict(row)
                    for p, row in (payload.get("rows") or {}).items()
                }
            # rational restore omitted in compact form — rebuilt from observations if needed

        obs = self.store.list_observations()
        if obs:
            self.seq = max(o["sequence_number"] for o in obs)
            # Rebuild from observations for integrity (authoritative evidence)
            self.kernel = LearningKernel(
                state_dim=self.kernel.state_dim, action_dim=self.kernel.action_dim
            )
            for o in obs:
                observation = Observation.from_dict(o)
                if len(observation.state_before) == self.kernel.state_dim:
                    self.kernel.learn_binary_observation(observation)

    def predict(
        self,
        domain_id: str,
        state_before: Sequence[int],
        action: Sequence[int],
        *,
        mode: str | None = None,
        disabled_ids: set[str] | None = None,
        learn: bool = False,
    ) -> dict[str, Any]:
        if learn:
            raise ValueError("held-out / readonly predict must not enable learning")
        if not self.resources.check(label="predict"):
            return {"status": "resource_stopped", "reason": self.resources.stop_reason}
        return predict_hybrid(
            self.kernel,
            self.graph,
            domain_id,
            state_before,
            action,
            mode=mode or self.predict_mode,
            disabled_ids=disabled_ids,
        )

    def predict_readonly(
        self, domain_id: str, state_before: Sequence[int], action: Sequence[int]
    ) -> dict[str, Any]:
        return self.predict(domain_id, state_before, action, learn=False)

    def commit_prediction(
        self,
        domain_id: str,
        state_before: Sequence[int],
        action: Sequence[int],
        *,
        mode: str | None = None,
        prospective: bool = True,
    ) -> dict[str, Any]:
        """Persist prediction before any outcome is available (Mission 2 §1.5)."""
        if not self.resources.check(label="commit_prediction"):
            raise RuntimeError(self.resources.stop_reason)
        prediction = self.predict(domain_id, state_before, action, mode=mode, learn=False)
        pred_id = str(uuid.uuid4())
        pred_rec = {
            "id": pred_id,
            "observation_id": None,
            "domain_id": domain_id,
            "state_before": list(state_before),
            "action": list(action),
            "status": prediction.get("status"),
            "predicted_after": prediction.get("predicted_after"),
            "predicted_delta": prediction.get("predicted_delta"),
            "channel_status": prediction.get("channel_status"),
            "cognon_ids": prediction.get("cognon_ids"),
            "path": prediction.get("path"),
            "evidence": prediction.get("evidence"),
            "timestamp": _now(),
            "committed_before_outcome": prospective,
            "prediction_protocol": "prospective" if prospective else "retrospective_before_update",
            "model_version": {
                "cognon_ids": sorted(self.graph.cognons.keys()),
                "seq": self.seq,
            },
        }
        self.store.begin()
        try:
            self.store.save_prediction(pred_rec)
            self.store.commit()
        except Exception:
            self.store.rollback()
            raise
        self.pending_predictions[pred_id] = pred_rec
        return pred_rec

    def observe_outcome(
        self,
        prediction_id: str,
        state_after: Sequence[int],
        *,
        source: str = "experiment",
        observation_id: str | None = None,
    ) -> dict[str, Any]:
        """Learn only after a prediction_id was committed."""
        pred = self.pending_predictions.get(prediction_id)
        if pred is None:
            pred = self.store.get_prediction(prediction_id)
        if pred is None:
            raise ValueError(f"unknown prediction_id {prediction_id}")
        if pred.get("observation_id") is not None:
            raise ValueError(f"double reveal rejected for prediction_id {prediction_id}")
        self.pending_predictions[prediction_id] = pred
        self.seq += 1
        obs = make_observation(
            domain_id=pred["domain_id"],
            sequence_number=self.seq,
            state_before=pred["state_before"],
            action=pred["action"],
            state_after=state_after,
            source=source,
            observation_id=observation_id,
        )
        return self.process_transition(obs, prediction_id=prediction_id)

    def process_transition(
        self, observation: Observation, *, prediction_id: str | None = None
    ) -> dict[str, Any]:
        if self.paused:
            return {"status": "paused"}
        if not self.resources.check(label="process_transition"):
            return {"status": "resource_stopped", "reason": self.resources.stop_reason}
        observation.validate(
            state_len=self.kernel.state_dim, action_len=self.kernel.action_dim
        )
        if self.store.observation_exists(observation.id):
            raise ValueError(f"duplicate observation id {observation.id}")

        if prediction_id:
            stored = self.store.get_prediction(prediction_id)
            if stored is None or stored.get("observation_id") is not None:
                raise ValueError("prediction is missing or its outcome was already observed")
            if (stored["domain_id"] != observation.domain_id or
                    list(stored["state_before"]) != list(observation.state_before) or
                    list(stored["action"]) != list(observation.action)):
                raise ValueError("outcome inputs do not match the committed prediction")
            self.pending_predictions[prediction_id] = stored

        # Prefer previously committed prediction; else predict now (still before learn).
        if prediction_id and prediction_id in self.pending_predictions:
            pred_rec = dict(self.pending_predictions[prediction_id])
            prediction = {
                "status": pred_rec.get("status"),
                "predicted_after": pred_rec.get("predicted_after"),
                "predicted_delta": pred_rec.get("predicted_delta"),
                "channel_status": pred_rec.get("channel_status"),
                "cognon_ids": pred_rec.get("cognon_ids"),
                "path": pred_rec.get("path"),
                "evidence": pred_rec.get("evidence"),
            }
            predicted_after = prediction.get("predicted_after")
        else:
            # Strict ordering: commit prediction row in its own transaction first.
            committed = self.commit_prediction(
                observation.domain_id,
                observation.state_before,
                observation.action,
                prospective=False,
            )
            prediction_id = committed["id"]
            pred_rec = dict(committed)
            prediction = committed
            predicted_after = prediction.get("predicted_after")

        actual = list(observation.state_after)
        if predicted_after is not None:
            error = [int(p) ^ int(a) for p, a in zip(predicted_after, actual)]
            error_status = "match" if sum(error) == 0 else "mismatch"
        else:
            error = None
            error_status = "unknown_prediction"

        pred_rec["observation_id"] = observation.id
        pred_rec["prediction_error"] = error
        pred_rec["error_status"] = error_status
        pred_rec["id"] = prediction_id or pred_rec.get("id") or str(uuid.uuid4())

        self.store.begin()
        try:
            self.store.save_observation(observation.to_dict())
            self.store.save_prediction(pred_rec)

            learn_report = self.kernel.learn_binary_observation(observation)
            proposed = extract_cognons(
                self.kernel, observation.domain_id, next_id_fn=self.structure.next_cognon_id
            )
            events = self._reconcile_domain(observation.domain_id, proposed)

            self._persist_bases(observation.domain_id)
            self.store.replace_cognons([c.to_dict() for c in self.graph.cognons.values()])
            self.store.replace_connections([c.to_dict() for c in self.graph.connections])
            self.store.replace_function_library(
                [asdict_func(f) for f in self.library.functions.values()],
                [asdict_bind(b) for b in self.library.bindings],
            )
            for ev in events:
                self.store.append_structural_event(
                    {**ev, "observation_id": observation.id, "t": _now()}
                )

            self.store.commit()
        except Exception:
            self.store.rollback()
            self._restore()
            raise
        if prediction_id:
            self.pending_predictions.pop(prediction_id, None)

        report = {
            "observation": observation.to_dict(),
            "prediction": pred_rec,
            "learn": learn_report,
            "structural_events": events,
            "cognons": [
                c.to_dict()
                for c in self.graph.cognons.values()
                if c.domain_id == observation.domain_id
            ],
            "family": self.kernel.family_report(observation.domain_id),
        }
        self.last_events = events
        self.last_report = report
        return report

    def _reconcile_domain(self, domain_id: str, proposed: list[Cognon]) -> list[dict[str, Any]]:
        # Remove existing non-composed units for domain, then reconcile
        for cid, c in list(self.graph.cognons.items()):
            if c.domain_id == domain_id and not c.parent_ids:
                # version archive
                self.structure.archive.append(c)
                del self.graph.cognons[cid]
        self.graph.output_index = {
            k: v for k, v in self.graph.output_index.items() if k[0] != domain_id
        }
        events = []
        for p in proposed:
            if not p.id:
                p.id = self.structure.next_cognon_id()
            while p.id in self.graph.cognons:
                p.id = self.structure.next_cognon_id()
            self.graph.add_cognon(p)
            self.library.register(p)
            events.append(
                {
                    "type": "create_or_refresh",
                    "cognon_id": p.id,
                    "function": ast_to_string(p.function_ast),
                    "outputs": list(p.output_bindings),
                    "status": p.status,
                }
            )
        self.graph.build_connections_from_cognons()
        self.structure.events.extend(events)
        return events

    def _persist_bases(self, domain_id: str) -> None:
        for deg, fam in self.kernel.gf2_families.get(domain_id, {}).items():
            basis_id = f"{domain_id}:gf2:d{deg}"
            payload = {
                "rows": {str(p): row.to_dict() for p, row in fam.basis.items()}
            }
            self.store.save_constraint_basis(
                basis_id, domain_id, "gf2", deg, fam.conflict_mask, payload
            )

    def submit_binary(
        self,
        domain_id: str,
        state_before: Sequence[int],
        action: Sequence[int],
        state_after: Sequence[int],
        *,
        source: str = "founder",
    ) -> dict[str, Any]:
        self.seq += 1
        obs = make_observation(
            domain_id=domain_id,
            sequence_number=self.seq,
            state_before=state_before,
            action=action,
            state_after=state_after,
            source=source,
        )
        return self.process_transition(obs)

    def handle_interaction(
        self,
        text: str,
        *,
        session_id: str = "default",
        modality: str = "TEXT",
        source_id: str = "founder",
        confirmed_meaning: dict | None = None,
    ) -> dict[str, Any]:
        payload = {"text": text}
        if confirmed_meaning is not None:
            if not isinstance(confirmed_meaning, dict):
                raise ValueError("confirmed_meaning must be an object")
            payload["confirmed_meaning"] = confirmed_meaning
        ev = make_event(
            modality=modality if modality in {"TEXT", "SPEECH", "CORRECTION"} else "TEXT",
            session_id=session_id,
            source_id=source_id,
            payload=payload,
            provenance={"adapter": "local_interpretation", "kind": "user_statement"},
        )
        return self._execute_event(ev)

    def _execute_event(self, event: GenesisEvent, handler=None) -> dict[str, Any]:
        """One transaction for evidence, acquired updates, trace, and visible turn."""
        if self.paused or not self.resources.check(label=event.modality.lower()):
            raise RuntimeError("runtime is paused" if self.paused else str(self.resources.stop_reason))
        event.validate()
        started = time.monotonic()
        before = self.ops.learner_revision()
        self.activity = {"state": "working", "operation": event.modality.lower(),
                         "event_id": event.event_id, "started_at": _now()}
        try:
            with self.store.transaction():
                self.ops.ingest(event)
                resp = handler(event) if handler is not None else self.interact.handle_event(event)
                after = self.ops.learner_revision()
                derivation = {"engine_revision": self.ops._engine_revision,
                    "learner_revision_before": before, "learner_revision_after": after,
                    "acquired_state_changed": before != after,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
                    **resp.derivation}
                resp.derivation = derivation
                turn = {"event": event.to_dict(), "response": resp.to_dict(),
                    "engine_revision": self.ops._engine_revision, "learner_revision": after,
                    "learner_revision_before": before}
                self.ops.record_trace({"op": "interaction", "event_id": event.event_id,
                    "evidence_ids": resp.evidence_ids, "cognon_ids": resp.cognon_ids, **derivation})
                self.store.save_turn(turn)
                self.concepts.log_interaction(turn)
        except Exception:
            # Rollback acquired objects in memory as well as their SQLite rows.
            self.mind = Mind(self.store.conn)
            self.interact = InteractionEngine(self.concepts, mind=self.mind)
            self.interact.ops = self.ops
            self.ops.evidence.clear()
            self.ops.traces = self.store.list_traces()
            self._restore()
            raise
        finally:
            self.activity = {"state": "idle", "operation": None}
        # Keep engineer bulk-seed out of the conversational thread UI.
        sid = str((turn.get("event") or {}).get("session_id") or "")
        src = str((turn.get("event") or {}).get("source_id") or "")
        if not (
            sid.startswith("engineer")
            or src in {"world_fabric", "engineer_seed", "engineer_teacher"}
        ):
            self.chat_history.append(turn)
            self.chat_history = self.chat_history[-200:]
        return turn

    def learn_numeric(self, observations: list, variables: list[str], **options) -> dict[str, Any]:
        if not 2 <= len(observations) <= 256 or not 1 <= len(variables) <= 8:
            raise ValueError("provide 2–256 examples and 1–8 variables")
        if any(not isinstance(v, str) or not v.isidentifier() or len(v) > 64 for v in variables) or len(set(variables)) != len(variables):
            raise ValueError("variable names must be unique identifiers")
        if any(not isinstance(env, dict) or set(env) != set(variables) for env, _ in observations):
            raise ValueError("each example must provide exactly the declared variables")
        event = make_event(modality="DOCUMENT", session_id=options.pop("session_id", "learning"),
            source_id="teacher", payload={"kind": "numeric_examples", "variables": variables,
                "observations": [{"env": env, "y": y} for env, y in observations]},
            provenance={"kind": "user_statement"})
        result = {}
        def learn(ev):
            result.update(self.mind.learn_from_pairs(observations, variables,
                evidence_tag=ev.event_id, **options))
            cid = result.get("cognon_id")
            return make_response(
                f"I fitted a candidate rule: {result['best']['expression']}." if cid else
                "I did not find a rule that fits these examples within the search budget.",
                cognon_ids=[cid] if cid else [], evidence_ids=[ev.event_id],
                uncertainty="conditional_on_supplied_grammar" if cid else "no_fitting_program",
                derivation={"path": "learn_from_observed_examples", "search": result.get("meta", {}),
                    "created_new_unit": result.get("created_new_unit", False)})
        turn = self._execute_event(event, learn)
        return {**result, **turn}

    def handle_image(self, payload: dict, *, session_id: str = "default") -> dict[str, Any]:
        if not self.resources.check(label="image"):
            raise RuntimeError(self.resources.stop_reason)
        raw, observation = decode_observation(payload.get("data_base64", ""), payload.get("mime_type", ""))
        assets = self.store.path.parent / (self.store.path.stem + "_assets")
        assets.mkdir(parents=True, exist_ok=True)
        suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[observation["mime_type"]]
        asset = assets / (observation["content_hash"] + suffix)
        # Persist raw evidence once. Conversation/API history contains the reference,
        # bounded descriptors and result, never repeated multi-megabyte base64 blobs.
        if not asset.exists():
            total = sum(p.stat().st_size for p in assets.iterdir() if p.is_file())
            if total + len(raw) > self.resources.storage_mib * 1024 * 1024:
                raise ValueError("image evidence storage budget exhausted")
            with asset.open("xb") as stream:
                stream.write(raw)
        label = str(payload.get("teach_label") or "").strip()
        event = make_event(modality="VISION", session_id=session_id, source_id="image_upload",
            payload={"kind": "image", "text": f"Image example: {label}" if label else "Image observation",
                "observation": observation, "teach_label": label, "positive": bool(payload.get("positive", True))},
            payload_ref=str(asset), provenance={"kind": "observation", "adapter": observation["feature_version"]})
        def perceive(ev):
            if label:
                example = self.images.teach(label, observation, ev.event_id, bool(payload.get("positive", True)))
                self.store.set_meta("image_library", json.dumps(self.images.to_dict()))
                concept = self.concepts.ensure_labeled_concept(label, ev.event_id)
                binding = {"modality": "IMAGE", "example_id": example["example_id"], "content_hash": observation["content_hash"]}
                if binding not in concept.modality_bindings:
                    concept.modality_bindings.append(binding)
                    self.concepts.upsert_concept(concept)
                return make_response(f"I saved this visual example as ‘{label}’." if example["created"] else
                    f"This exact visual example is already recorded as ‘{label}’.",
                    evidence_ids=[ev.event_id], referenced_concepts=[concept.concept_id],
                    uncertainty="user_supplied_visual_label", derivation={"path": "visual_example_learning",
                        "example_id": example["example_id"], "created": example["created"], "scope": observation["scope"]})
            match = self.images.recognize(observation)
            if match["status"] == "matched_example":
                text = f"This resembles the visual example you called ‘{match['label']}’."
            elif match["status"] == "ambiguous":
                text = "More than one taught visual label fits. Which of these do you mean: " + ", ".join(c["label"] for c in match["candidates"][:3]) + "?"
            else:
                text = "I don't have a matching visual example yet. Give this image a label to teach me."
            return make_response(text, evidence_ids=[ev.event_id] + ([match["evidence_id"]] if match.get("evidence_id") else []),
                uncertainty="visual_similarity_not_semantic_certainty", derivation={"path": "acquired_visual_exemplars", "recognition": match})
        turn = self._execute_event(event, perceive)
        return {**turn, "image": {k: v for k, v in observation.items() if k != "descriptor"}}

    def handle_research(self, query: str, *, allow_network: bool = False,
                        session_id: str = "default") -> dict[str, Any]:
        from .research_broker import ResearchBroker
        if self.paused or not self.resources.check(label="research"):
            raise RuntimeError("runtime is paused" if self.paused else str(self.resources.stop_reason))
        self.activity = {"state": "working", "operation": "read_public_source", "started_at": _now()}
        try:
            result = ResearchBroker(self.resources, allow_network=allow_network).retrieve(query)
        finally:
            self.activity = {"state": "idle", "operation": None}
        if result.get("status") != "ok" or not result.get("record"):
            return result
        event = self.source_event(result, session_id)
        turn = self._execute_event(event, lambda ev: self.remember_source(ev, result))
        return {**result, **turn, "evidence_id": event.event_id}

    def source_event(self, result: dict, session_id: str) -> GenesisEvent:
        record = result["record"]
        return make_event(modality="DOCUMENT", session_id=session_id, source_id=record["url"],
            payload={"kind": "retrieved_source", "text": "Read source: " + record["url"],
                "record": record}, provenance={"kind": "retrieved_claim", "mode": result.get("mode"),
                "content_hash": record["content_hash"], "not_independently_verified": True})

    def remember_source(self, ev: GenesisEvent, result: dict):
        from .concepts import Relation
        record = result["record"]
        concept = self.concepts.ensure_labeled_concept(record["title"][:160] or record["url"], ev.event_id)
        relation = Relation(relation_id="source_" + ev.event_id, type="HAS_PROPERTY",
            subject_id=concept.concept_id, object_value=record["relevant_passage"], object_is_concept=False,
            context="source_excerpt", evidence_ids=[ev.event_id],
            provenance={"source": record["url"], "mode": result.get("mode"),
                "not_independently_verified": True, "excluded_from_world_inference": True},
            uncertainty="source_reported_claim")
        self.concepts.upsert_relation(relation)
        text = "I saved a source excerpt from " + record["title"] + ":\n\n" + record["relevant_passage"]
        return make_response(text, referenced_concepts=[concept.concept_id], evidence_ids=[ev.event_id],
            uncertainty="source_reported_claim", derivation={"path": "public_source_reading",
                "url": record["url"], "retrieval_date": record["retrieval_date"],
                "content_hash": record["content_hash"], "mode": result.get("mode"),
                "scope": "retrieval_and_excerpt_memory"})

    def capabilities(self) -> dict[str, Any]:
        import importlib.util
        return {
            "conversation": {"available": True, "scope": "bounded_compositional_language"},
            "generic_teaching": {"available": hasattr(self.interact, "teach_interpretation")},
            "image": {"available": importlib.util.find_spec("PIL") is not None,
                "max_bytes": MAX_IMAGE_BYTES, "mime_types": list(MIME_FORMATS),
                "scope": "learned_visual_exemplar_matching", "general_scene_understanding": False},
            "research": {"available": True, "mode": "public_url", "requires_explicit_request": True,
                "search_provider": None},
            "speech": {"available": False, "mode": "browser_local_when_supported",
                "hardware_acceptance": "unverified"},
            "gesture": {"available": True, "mode": "provided_landmark_sequences",
                "camera_landmark_extractor": "not_installed"},
            "autonomous_learning": {"status": "not_started_by_this_app"},
            "general_intelligence": "unestablished", "subjective_experience": "unestablished",
        }

    def backup_sqlite(self, dest_dir: str | Path | None = None) -> dict[str, Any]:
        """Consistent SQLite backup via sqlite3 backup API. Does not touch Genesis V1 NPZ."""
        from datetime import datetime as _dt

        src = Path(self.store.path)
        stamp = _dt.now().strftime("%Y%m%d-%H%M%S")
        out_root = Path(dest_dir) if dest_dir else (
            Path(__file__).resolve().parents[3] / "archive" / f"cognon_sqlite_backup_{stamp}"
        )
        out_root.mkdir(parents=True, exist_ok=True)
        dest = out_root / "cognon_v1.sqlite"
        # Online backup through the open connection
        dest_conn = __import__("sqlite3").connect(str(dest))
        try:
            self.store.conn.backup(dest_conn)
            dest_conn.commit()
        finally:
            dest_conn.close()
        meta = {
            "created_utc": _dt.utcnow().isoformat() + "Z",
            "source": str(src),
            "dest": str(dest),
            "learner_revision": self.ops.learner_revision(),
            "mind_cognons": len(self.mind.cognons),
            "concepts": len(self.concepts.all_concepts()),
            "note": "Cognon SQLite only — original Genesis NPZ checkpoint is separate",
        }
        (out_root / "BACKUP_META.json").write_text(
            __import__("json").dumps(meta, indent=2)
        )
        return meta

    def teach_gesture(
        self, label: str, features: list, *, positive: bool = True
    ) -> dict[str, Any]:
        eid = self.gestures.add(label, features, positive=positive)
        # bind label into concept memory
        c = self.concepts.ensure_labeled_concept(label, evidence_id=eid)
        self._persist_gestures()
        return {"example_id": eid, "label": label, "positive": positive, "concept_id": c.concept_id}

    def recognize_gesture(self, features: list) -> dict[str, Any]:
        rec = self.gestures.classify(features)
        episode = self.gesture_episodes.update(rec)
        return {"recognition": rec, "episode": episode}

    def teach_object(
        self, label: str, frame: list, *, positive: bool = True, value: int | None = None
    ) -> dict[str, Any]:
        taught = self.objects.add_from_frame(label, frame, positive=positive, value=value)
        if taught.get("example_id"):
            c = self.concepts.ensure_labeled_concept(label, evidence_id=taught["example_id"])
            taught["concept_id"] = c.concept_id
            self._persist_objects()
        return taught

    def recognize_object(self, frame: list) -> dict[str, Any]:
        return self.objects.classify_frame(frame)

    def handle_vision_event(self, payload: dict[str, Any], *, session_id: str = "default") -> dict[str, Any]:
        if payload.get("kind") == "image":
            return self.handle_image(payload, session_id=session_id)
        if len(json.dumps(payload)) > 256 * 1024:
            raise ValueError("feature observation exceeds 256 KiB")
        if payload.get("features") and len(payload["features"]) > 120:
            raise ValueError("gesture sequence exceeds 120 frames")
        ev = make_event(
            modality="VISION",
            session_id=session_id,
            source_id="camera_adapter",
            payload=payload,
            provenance={"adapter": "supplied_feature_observation", "kind": "observation"},
            confidence=payload.get("confidence"),
        )
        def perceive(event):
            derived = dict(payload)
            if payload.get("kind") == "gesture_features" and payload.get("features"):
                if payload.get("teach_label"):
                    taught = self.teach_gesture(str(payload["teach_label"]), payload["features"],
                        positive=bool(payload.get("positive", True)))
                    derived.update(kind="gesture_episode", label=taught["label"], phase="TEACH")
                else:
                    out = self.recognize_gesture(payload["features"])
                    rec, episode = out["recognition"], out["episode"]
                    if episode and episode.get("phase") == "START" and rec.get("label"):
                        derived.update(kind="gesture_episode", label=rec["label"], phase="START", distance=rec.get("distance"))
                    else:
                        derived.update(kind="hand_frame", recognition=rec)
            elif payload.get("kind") in {"frame_objects", "visual_frame"} and payload.get("frame"):
                if payload.get("teach_label"):
                    taught = self.teach_object(str(payload["teach_label"]), payload["frame"],
                        positive=bool(payload.get("positive", True)), value=payload.get("value"))
                    derived.update(kind="object_episode", label=payload["teach_label"], phase="TEACH", taught=taught)
                else:
                    rec = self.recognize_object(payload["frame"])
                    derived.update(kind="object_episode", label=rec.get("label"), phase="RECOGNIZE", recognition=rec)
            # Raw evidence remains immutable. Only the response uses derived
            # recognizer output; it is not written back over the observation.
            response = self.interact._handle_vision(replace(event, payload=derived))
            response.derivation.update(path="supplied_feature_recognition", derived=derived)
            return response
        return self._execute_event(ev, perceive)

    def snapshot(self) -> dict[str, Any]:
        # Mind-first living graph: typed Cognons + abstractions + concepts.
        # No mandatory Input→Feature→Output columns — those are logical kinds only.
        mind_snap = self.mind.snapshot()
        mind_cognons = list(mind_snap.get("cognons") or [])
        library = list(mind_snap.get("library") or [])
        lib_by_id = {str(e.get("id")): e for e in library if e.get("id")}

        def _ensure_expr(c: dict[str, Any]) -> str:
            if c.get("function_str"):
                return str(c["function_str"])
            app = c.get("applicability") or {}
            expr = app.get("expr") or str(c.get("expression") or c.get("id") or "")
            c["function_str"] = expr
            return expr

        with_deps = [c for c in mind_cognons if c.get("dependencies")]
        without = [c for c in mind_cognons if not c.get("dependencies")]
        selected: list[dict[str, Any]] = []
        seen_c: set[str] = set()
        for c in list(reversed(with_deps))[:40] + list(reversed(without))[:32]:
            cid = c.get("id")
            if not cid or cid in seen_c:
                continue
            seen_c.add(cid)
            _ensure_expr(c)
            selected.append(c)

        used_abs: set[str] = set()
        for c in selected:
            for dep in c.get("dependencies") or []:
                used_abs.add(str(dep))
        abs_nodes: list[dict[str, Any]] = []
        for aid in list(used_abs)[:48]:
            abs_nodes.append(lib_by_id.get(aid) or {"id": aid, "expression": aid})
        if len(abs_nodes) < 14:
            for e in library:
                eid = str(e.get("id") or "")
                if not eid or eid in used_abs:
                    continue
                abs_nodes.append(e)
                used_abs.add(eid)
                if len(abs_nodes) >= 20:
                    break

        concept_snap = self.concepts.snapshot()
        all_concepts = list(concept_snap.get("concepts") or [])
        concept_by_id = {
            str(c.get("concept_id")): c for c in all_concepts if c.get("concept_id")
        }
        relations = [r for r in (concept_snap.get("relations") or []) if r.get("active")]
        # Prefer concepts that participate in concept↔concept relations so edges render.
        cc_degree: dict[str, int] = {}
        for r in relations:
            if not r.get("object_is_concept"):
                continue
            sid = str(r.get("subject_id") or "")
            oid = str(r.get("object_value") or "")
            if sid:
                cc_degree[sid] = cc_degree.get(sid, 0) + 1
            if oid:
                cc_degree[oid] = cc_degree.get(oid, 0) + 1
        for r in relations:
            sid = r.get("subject_id")
            if sid:
                cc_degree.setdefault(str(sid), 0)
        ranked_concept_ids = sorted(
            cc_degree.keys(), key=lambda cid: (-cc_degree.get(cid, 0), cid)
        )
        # Live fire: pull activated labels into the visible graph first.
        act_live = getattr(self.interact, "last_activation", None) or {}
        act_strength: dict[str, float] = {}
        for pair in act_live.get("activation_top") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                act_strength[str(pair[0]).casefold()] = float(pair[1] or 0)
            elif isinstance(pair, dict):
                act_strength[str(pair.get("label") or "").casefold()] = float(
                    pair.get("strength") or 0
                )
        label_to_cid: dict[str, str] = {}
        for c in all_concepts:
            cid = str(c.get("concept_id") or "")
            for lab in c.get("labels") or []:
                key = str(lab).casefold()
                if key and key not in label_to_cid:
                    label_to_cid[key] = cid

        concept_nodes: list[dict[str, Any]] = []
        have: set[str] = set()
        # Activated concepts must be visible so the mind can light them.
        for lab, strength in sorted(act_strength.items(), key=lambda kv: -kv[1]):
            cid = label_to_cid.get(lab)
            c = concept_by_id.get(cid) if cid else None
            if not c or cid in have:
                continue
            concept_nodes.append(c)
            have.add(cid)
            if len(concept_nodes) >= 24:
                break
        for cid in ranked_concept_ids:
            c = concept_by_id.get(cid)
            if not c or cid in have:
                continue
            concept_nodes.append(c)
            have.add(cid)
            if len(concept_nodes) >= 56:
                break
        if len(concept_nodes) < 24:
            for c in reversed(all_concepts):
                cid = str(c.get("concept_id") or "")
                if not cid or cid in have or not (c.get("labels") or []):
                    continue
                concept_nodes.append(c)
                have.add(cid)
                if len(concept_nodes) >= 32:
                    break

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        node_ids: set[str] = set()

        for c in concept_nodes:
            cid = str(c.get("concept_id"))
            labs = c.get("labels") or []
            label = str(labs[0]) if labs else cid[:12]
            fire = max(
                (act_strength.get(str(lab).casefold()) or 0.0 for lab in labs),
                default=0.0,
            )
            base = min(1.0, 0.3 + 0.04 * len(c.get("evidence_ids") or []))
            nodes.append(
                {
                    "id": cid,
                    "kind": "concept",
                    "label": label[:32],
                    "expr": "",
                    "origin": "concept",
                    "activity": min(1.0, max(base, 0.35 + fire * 0.65)),
                    "fire": round(fire, 4),
                }
            )
            node_ids.add(cid)

        # Unknowns as first-class holes in the fabric (not text cards).
        gap_keys: list[str] = []
        try:
            for key, g in (self.interact.activation.open_gaps or {}).items():
                if isinstance(g, dict) and str(g.get("status") or "open") != "open":
                    continue
                terms = (g or {}).get("terms") if isinstance(g, dict) else None
                focus = (terms[0] if isinstance(terms, list) and terms else None) or key
                gap_keys.append(str(focus))
        except Exception:
            gap_keys = []
        if act_live.get("unknown"):
            terms = act_live.get("seeds") or []
            g0 = str(terms[0] if terms else (act_live.get("gap") or "unknown"))
            # Prefer the bare unknown word over the long gap sentence.
            if "no acquired concept" in g0.casefold() and terms:
                g0 = str(terms[0])
            if g0 and g0.casefold() not in {k.casefold() for k in gap_keys}:
                gap_keys.insert(0, g0)
        for gkey in gap_keys[:8]:
            gid = f"gap:{gkey.casefold()}"
            if gid in node_ids:
                continue
            nodes.append(
                {
                    "id": gid,
                    "kind": "gap",
                    "label": gkey[:32],
                    "expr": "",
                    "origin": "gap",
                    "activity": 0.85,
                    "fire": 0.0,
                    "unknown": True,
                }
            )
            node_ids.add(gid)

        for e in abs_nodes:
            aid = str(e.get("id"))
            nodes.append(
                {
                    "id": aid,
                    "kind": "abstraction",
                    "label": aid[:16],
                    "expr": str(e.get("expression") or ""),
                    "origin": "abstraction",
                    "activity": 0.5
                    + min(0.4, 0.05 * float(e.get("success") or 0)),
                }
            )
            node_ids.add(aid)

        for c in selected:
            cid = str(c.get("id"))
            expr = _ensure_expr(c)
            origin = str(c.get("origin") or "")
            usage = c.get("usage_statistics") or {}
            hits = float(usage.get("success") or 0) + float(usage.get("fail") or 0)
            nodes.append(
                {
                    "id": cid,
                    "kind": "cognon",
                    "label": (expr or cid)[:40],
                    "expr": expr,
                    "origin": origin,
                    "activity": min(
                        1.0,
                        0.4
                        + (0.25 if c.get("dependencies") else 0)
                        + 0.03 * hits,
                    ),
                }
            )
            node_ids.add(cid)

        for c in selected:
            cid = str(c.get("id"))
            for dep in c.get("dependencies") or []:
                src = str(dep)
                if src in node_ids and cid in node_ids:
                    edges.append({"source": src, "target": cid, "type": "APPLY"})

        for r in relations:
            if not r.get("object_is_concept"):
                continue
            sid = str(r.get("subject_id") or "")
            oid = str(r.get("object_value") or "")
            if sid in node_ids and oid in node_ids:
                edges.append(
                    {
                        "source": sid,
                        "target": oid,
                        "type": str(r.get("type") or "REL"),
                    }
                )

        # Soft bridges: shared-origin cognons near abstractions they name in expr
        for c in selected:
            cid = str(c.get("id"))
            expr = str(c.get("function_str") or "")
            for aid in list(used_abs)[:48]:
                if aid in expr and aid in node_ids and cid in node_ids:
                    if not any(
                        e["source"] == aid and e["target"] == cid for e in edges
                    ):
                        if "Abs_" in aid or aid.startswith("Abs"):
                            edges.append(
                                {"source": aid, "target": cid, "type": "USES"}
                            )

        learned_ids = [
            str(c.get("id"))
            for c in selected
            if c.get("id") and not (c.get("dependencies") or [])
        ]
        composed_ids = [
            str(c.get("id"))
            for c in selected
            if c.get("id") and (c.get("dependencies") or [])
        ]
        concept_labels = [
            str((c.get("labels") or ["?"])[0])[:28] for c in concept_nodes[:20]
        ]
        abs_ids = [str(e.get("id")) for e in abs_nodes if e.get("id")]

        def _concept_name(cid: str) -> str:
            c = concept_by_id.get(str(cid))
            if not c:
                return str(cid)[:10]
            labs = c.get("labels") or []
            return str(labs[0]) if labs else str(cid)[:10]

        recent_laws: list[str] = []
        seen_law: set[str] = set()
        for c in reversed(mind_cognons):
            expr = _ensure_expr(c).strip()
            if not expr or expr in seen_law:
                continue
            seen_law.add(expr)
            origin = str(c.get("origin") or "")
            tag = "reuse" if "abstraction" in origin or "reused" in origin else "law"
            recent_laws.append(expr if tag == "law" else f"{expr} · reused")
            if len(recent_laws) >= 4:
                break

        rel_phrase = {
            "IS_A": "is a",
            "HAS_PROPERTY": "is/has",
            "LOCATED_IN": "is in",
            "USED_FOR": "is used for",
            "OWNED_BY": "belongs to",
            "PART_OF": "is part of",
            "CAN": "can",
            "BEFORE": "comes before",
            "REQUIRES": "requires",
            "ENABLES": "enables",
            "CAUSES": "causes",
            "SAME_AS": "is the same as",
            "DIFFERENT_FROM": "differs from",
            "MEANS": "means",
        }
        import re as _re

        def _synthetic_label(name: str) -> bool:
            n = (name or "").strip().lower()
            return bool(_re.fullmatch(
                r"(?:tash|odox|mirk|vek|bead|item|gadget|school|market|tower|"
                r"bridge|garden|museum|pixel|blob|orb|nova|va)\d*|"
                r"session_notes|concept_[a-f0-9]+",
                n,
            )) or bool(_re.search(r"\d{2,}$", n))

        recent_relations: list[str] = []
        knowing: list[str] = []
        color_seen: set[str] = set()
        for r in reversed(relations):
            if r.get("negated"):
                continue
            rtype = str(r.get("type") or "REL")
            if rtype in ("HAS_LABEL", "NAMED"):
                continue
            subj = _concept_name(str(r.get("subject_id") or ""))
            if r.get("object_is_concept"):
                obj = _concept_name(str(r.get("object_value") or ""))
            else:
                obj = str(r.get("object_value") or "")[:28]
            if not subj or not obj:
                continue
            if _synthetic_label(subj) or _synthetic_label(obj):
                continue
            phrase = rel_phrase.get(rtype, rtype.lower().replace("_", " "))
            # One color claim per subject in Knowing — latest wins (we walk newest-first).
            if rtype == "HAS_PROPERTY":
                facet = str(((r.get("provenance") or {}).get("facet") or "")).lower()
                obj_l = obj.casefold()
                color_words = {
                    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
                    "black", "white", "grey", "gray", "cyan", "magenta", "gold", "silver",
                    "violet", "indigo", "teal", "maroon", "beige", "tan", "navy", "crimson",
                    "scarlet", "azure", "turquoise", "lavender", "olive", "coral", "ivory",
                }
                if facet == "color" or obj_l in color_words:
                    if subj in color_seen:
                        continue
                    color_seen.add(subj)
            line = f"{subj} {phrase} {obj}"
            if line in knowing:
                continue
            knowing.append(line)
            if rtype != "HAS_PROPERTY" or len(recent_relations) < 6:
                if line not in recent_relations:
                    recent_relations.append(line)
            if len(knowing) >= 12:
                break
        recent_relations = recent_relations[:6]

        pending_n = len(self.pending_predictions)
        resources = self.resources.snapshot()
        if self.paused:
            now_line = "Paused — not accepting new work"
        elif not resources.get("accepting_work", True):
            now_line = f"Stopped — {resources.get('stop_reason') or 'resource limit'}"
        elif pending_n:
            now_line = f"Predicting — {pending_n} open prediction(s) before outcome"
        elif self.chat_history:
            last = self.chat_history[-1]
            last_text = ""
            if isinstance(last, dict):
                last_text = str(
                    ((last.get("response") or {}).get("text"))
                    or ((last.get("event") or {}).get("payload") or {}).get("text")
                    or ""
                )
            now_line = (
                "Just spoke — " + last_text[:90]
                if last_text
                else "Listening — teach, ask, or correct"
            )
        else:
            now_line = "Listening — teach relationships, ask what it knows, or correct it"

        composed_n = sum(1 for c in mind_cognons if c.get("dependencies"))
        n_cognons = len(mind_cognons)
        n_abs = len(library)
        n_concepts = len(all_concepts)
        n_rels = len(relations)
        # Prefer live activation / open gaps over latest toy teach lines.
        act = getattr(self.interact, "last_activation", None) or {}
        gaps = []
        try:
            gaps = self.interact.activation.open_gap_lines(6)
        except Exception:
            gaps = []
        if act.get("fired"):
            knowing = list(act.get("fired") or [])[:12]
            summary = "Lit: " + "; ".join(knowing[:4]) + ("…" if len(knowing) > 4 else ".")
            if act.get("unknown"):
                summary = "Gap — " + (act.get("gap") or "unknown") + ". " + summary
        elif gaps:
            knowing = gaps[:12]
            summary = "Open gaps: " + "; ".join(gaps[:3]) + ("…" if len(gaps) > 3 else ".")
        elif n_concepts == 0 and n_rels == 0:
            summary = "Nothing experienced yet — speak, show, or correct it."
        elif knowing:
            summary = "Holding: " + "; ".join(knowing[:4]) + ("…" if len(knowing) > 4 else ".")
        else:
            summary = (
                f"Holding {n_concepts} concepts and {n_rels} relations"
                + (f", {n_cognons} learned laws" if n_cognons else "")
                + "."
            )
        if act.get("unknown") and act.get("pursuit"):
            now_line = "Closing gap — " + str(act["pursuit"][0])[:90]
        elif act.get("fired"):
            now_line = "Firing — " + "; ".join((act.get("fired") or [])[:2])[:90]
        briefing = {
            "now": now_line,
            "summary": summary,
            "activation": act,
            "gaps": gaps,
            "mode": self.predict_mode,
            "paused": self.paused,
            "accepting_work": bool(resources.get("accepting_work", True)),
            "counts": {
                "cognons": n_cognons,
                "composed": composed_n,
                "abstractions": n_abs,
                "concepts": n_concepts,
                "relations": n_rels,
                "observations": len(self.store.list_observations()),
                "pending_predictions": pending_n,
                "gestures": len(
                    {e.label for e in self.gestures.examples if e.positive}
                ),
                "objects": len(
                    {e.label for e in self.objects.examples if e.positive}
                ),
            },
            "recent_laws": recent_laws,
            "recent_relations": recent_relations,
            "knowing": knowing[:12],
            "graph": {"nodes": len(nodes), "edges": len(edges)},
        }

        if getattr(self, "cognon_units_mode", False):
            from .cognon_units import build_cognon_only_graph, mint_hypothesis_cognon

            last_fired = list(getattr(self.interact, "last_fired_cognons", None) or [])
            # Open unknowns → hypothesis Cognons (not gap ornaments).
            # Skip grammar fillers that are not knowledge gaps.
            _skip_hyp = {
                "thanks", "thank", "have", "the", "a", "an", "is", "of", "to",
                "and", "or", "but", "for", "with", "on", "in", "at", "by",
            }
            try:
                for key, g in (self.interact.activation.open_gaps or {}).items():
                    if isinstance(g, dict) and str(g.get("status") or "open") != "open":
                        continue
                    terms = (g or {}).get("terms") if isinstance(g, dict) else None
                    focus = (terms[0] if isinstance(terms, list) and terms else None) or key
                    if str(focus).strip().casefold() in _skip_hyp:
                        continue
                    hyp = mint_hypothesis_cognon(label=str(focus))
                    if hyp.id not in self.mind.cognons:
                        self.mind.register_cognon(hyp, consolidate=False)
            except Exception:
                pass
            unit_graph = build_cognon_only_graph(self.mind, last_fired=last_fired)
            nodes = unit_graph["nodes"]
            edges = unit_graph["edges"]
            n_cognons = len(self.mind.cognons)
            briefing = {
                "now": (
                    "Firing Cognons — " + ", ".join(last_fired[:3])
                    if last_fired
                    else f"Listening — {n_cognons} Cognon units"
                ),
                "summary": (
                    f"Cognon-as-unit mind: {n_cognons} units. "
                    "Each node is a typed Cognon; fire = use/predict."
                ),
                "activation": getattr(self.interact, "last_activation", None) or {},
                "gaps": [],
                "mode": self.predict_mode,
                "paused": self.paused,
                "accepting_work": bool(resources.get("accepting_work", True)),
                "counts": {
                    "cognons": n_cognons,
                    "composed": sum(1 for c in self.mind.cognons.values() if c.dependencies),
                    "abstractions": len(self.mind.library),
                    "concepts": 0,
                    "relations": 0,
                    "observations": len(self.store.list_observations()),
                    "pending_predictions": pending_n,
                    "gestures": 0,
                    "objects": 0,
                },
                "recent_laws": [
                    str((c.applicability or {}).get("expr") or c.id)
                    for c in list(self.mind.cognons.values())[-6:]
                ],
                "recent_relations": [
                    str((c.applicability or {}).get("expr") or "")
                    for c in self.mind.cognons.values()
                    if (c.applicability or {}).get("role") == "edge"
                ][-6:],
                "knowing": [
                    str((c.applicability or {}).get("expr") or c.id)
                    for c in self.mind.cognons.values()
                    if c.status == "active"
                ][-12:],
                "graph": {"nodes": len(nodes), "edges": len(edges)},
                "firing_now": unit_graph.get("firing_now") or [],
            }

        return {
            "engine_revision": self.ops._engine_revision,
            "learner_revision": self.ops.learner_revision(),
            "activity": dict(self.activity),
            "capabilities": self.capabilities(),
            "cognons": mind_cognons,
            "legacy_binary_cognons": [c.to_dict() for c in self.graph.cognons.values()],
            "connections": [
                {
                    "source_id": e["source"],
                    "target_id": e["target"],
                    "type": e["type"],
                }
                for e in edges
            ]
            or [c.to_dict() for c in self.graph.connections],
            "graph": {
                "nodes": nodes,
                "edges": edges,
                "layout": ("cognon_units" if getattr(self, "cognon_units_mode", False) else "organic_living"),
            },
            "briefing": briefing,
            "layers": {
                # Kept for inspect.html / regression; main UI uses graph.nodes.
                "sensory": concept_labels,
                "features": abs_ids[:24],
                "learned": learned_ids[:40],
                "composed": composed_ids[:40],
                "predictions": [
                    f"y:{c.get('id')}" for c in selected[-12:] if c.get("id")
                ],
                "mind": {
                    "cognons": len(mind_cognons),
                    "abstractions": len(library),
                    "library": len(library),
                    "graph_nodes": len(nodes),
                    "graph_edges": len(edges),
                },
                "legacy_binary_toy": self.graph.layers(),
            },
            "symbols": self.store.get_symbols(),
            "concepts": concept_snap,
            "mind": mind_snap,
            "chat_history": self.chat_history[-50:],
            "seq": self.seq,
            "paused": self.paused,
            "predict_mode": self.predict_mode,
            "architecture": ("cognon_units" if getattr(self, "cognon_units_mode", False) else "mind_first_typed_cognons"),
            "legacy_binary_toy": "regression_only",
            "gestures": {
                "example_count": len(self.gestures.examples),
                "labels": sorted({e.label for e in self.gestures.examples if e.positive}),
            },
            "objects": {
                "example_count": len(self.objects.examples),
                "labels": sorted({e.label for e in self.objects.examples if e.positive}),
            },
            "last_report": self.last_report,
            "resources": resources,
            "families": {
                d: self.kernel.family_report(d)
                for d in set(self.kernel.gf2_families) | set(self.kernel.rational_families)
            },
            "observations": briefing["counts"]["observations"],
            "pending_predictions": pending_n,
        }


def asdict_func(f) -> dict[str, Any]:
    return {
        "id": f.id,
        "field": f.field,
        "arity": f.arity,
        "canonical_ast": f.canonical_ast,
        "output_semantics": f.output_semantics,
        "hash": f.hash,
        "evidence_ids": list(f.evidence_ids),
    }


def asdict_bind(b) -> dict[str, Any]:
    return {
        "function_id": b.function_id,
        "domain_id": b.domain_id,
        "input_map": b.input_map,
        "output_bindings": list(b.output_bindings),
        "cognon_id": b.cognon_id,
    }
