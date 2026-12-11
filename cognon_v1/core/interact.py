"""Ordinary-language interaction → ConceptStore + Mind.

Supplied semantic adapter. Intelligence is acquired structure, not this parser.
"""

from __future__ import annotations

import re
import json
import uuid
from fractions import Fraction
from typing import Any

from .activation import ActivationEngine
from .concepts import ConceptStore, Relation, RELATION_TYPES
from .events import GenesisEvent, GenesisResponse, make_event, make_response
from .expr_search import numeric
from .semantic import SemanticOp, parse_semantic
from .relations import CONCEPT_OBJECT_TYPES, INHERITABLE, RelationReasoner
from .relation_kinds import RelationKindLibrary
from ..language.constructions import ConstructionLearner, normalize_meaning


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "what", "who", "where", "when",
    "why", "how", "do", "does", "did", "can", "could", "would", "should", "to",
    "of", "in", "on", "for", "and", "or", "not", "it", "this", "that", "with",
    "from", "as", "be", "been", "am", "i", "you", "we", "they", "me", "my",
}


def _focus_terms(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9']{1,24}", text.lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        if w not in out:
            out.append(w)
    return out[:6]


class InteractionEngine:
    def __init__(
        self,
        store: ConceptStore,
        mind: Any | None = None,
        *,
        allow_relation_kind_induce: bool = True,
    ) -> None:
        self.store = store
        self.mind = mind
        self.ops: Any | None = None  # CognitiveOps when wired by CognonRuntime
        self._numeric_pairs: list[tuple[float, float]] = []
        self._pending_numeric_pred: str | None = None
        self._last_numeric_cognon_id: str | None = None
        # session_id -> {context_key, x, y_pred, prediction_id, xname, yname}
        self._last_prediction: dict[str, dict[str, Any]] = {}
        # session_id -> last concept label mentioned in an answer (for "wrong, it's X")
        self._last_focus: dict[str, str] = {}
        self.session_topic: str | None = None
        self.session_topics: dict[str, str] = {}
        self.constructions = ConstructionLearner(store.conn)
        self.kinds = RelationKindLibrary(store.conn, allow_induce=allow_relation_kind_induce)
        self.last_fired_cognons: list[str] = []
        store.allow_acquired_types(self.kinds.known_kind_ids())
        self.reasoner = RelationReasoner(store, kinds=self.kinds)
        self.activation = ActivationEngine(store)
        self.last_activation: dict[str, Any] = {}
        store.conn.executescript("""
            CREATE TABLE IF NOT EXISTS language_numeric_examples (
                evidence_id TEXT PRIMARY KEY, context_key TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS language_numeric_example_context
                ON language_numeric_examples(context_key);
            CREATE TABLE IF NOT EXISTS language_numeric_bindings (
                context_key TEXT PRIMARY KEY, cognon_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS language_numeric_pending (
                context_key TEXT NOT NULL, input_value TEXT NOT NULL,
                prediction_id TEXT NOT NULL,
                PRIMARY KEY(context_key, input_value)
            );
        """)
        self._numeric_pending: dict[tuple[str, str], str] = {
            (context_key, input_value): prediction_id
            for context_key, input_value, prediction_id in store.conn.execute(
                "SELECT context_key,input_value,prediction_id FROM language_numeric_pending"
            )
        }

    @staticmethod
    def _numeric_context(op) -> tuple[str, str, str]:
        extra = op.extra or {}
        xname, yname = extra.get("xname") or "v", extra.get("yname") or "y"
        return json.dumps([extra.get("_session_id", "default"), xname, yname]), xname, yname

    def _bind_numeric(self, context_key: str, cognon_id: str) -> None:
        self.store.conn.execute(
            "INSERT INTO language_numeric_bindings VALUES (?,?) "
            "ON CONFLICT(context_key) DO UPDATE SET cognon_id=excluded.cognon_id",
            (context_key, cognon_id),
        )

    def _selected_numeric(self, op):
        if self.mind is None:
            return None
        context_key, xname, _ = self._numeric_context(op)
        row = self.store.conn.execute(
            "SELECT cognon_id FROM language_numeric_bindings WHERE context_key=?", (context_key,)
        ).fetchone()
        if row:
            chosen = self.mind.cognons.get(row[0])
            return chosen if chosen and chosen.status == "active" else None
        # Legacy state has no explicit task binding. One compatible unscoped
        # program can be used; several require clarification, never latest wins.
        candidates = [c for c in self.mind.cognons.values()
                      if c.status == "active" and not c.applicability.get("domain_id")
                      and len(c.typed_inputs) == 1 and c.typed_inputs[0].name == xname]
        return candidates[0] if len(candidates) == 1 else None

    def interpret(self, text: str, *, session_id: str = "default", source_id: str = "user",
                  use_acquired: bool = True) -> list[dict]:
        """Return competing typed meanings without mutating acquired state."""
        candidates = self.constructions.interpret(text) if use_acquired else []
        supplied = parse_semantic(text)
        if supplied.kind != "clarify" and supplied.relation != "STATEMENT":
            candidates.append({
                "kind": supplied.kind, "relation": supplied.relation,
                "subject": supplied.subject, "obj": supplied.obj,
                "extra": supplied.extra or {}, "origin": "supplied_grammar",
                "evidence_ids": [],
            })
        if not candidates:
            return [{
                "kind": supplied.kind, "relation": supplied.relation,
                "subject": supplied.subject, "obj": supplied.obj,
                "extra": supplied.extra or {}, "origin": "uninterpreted",
                "evidence_ids": [],
            }]
        grouped: dict[str, dict] = {}
        for candidate in candidates:
            candidate = dict(candidate)
            missing_reference = False
            for field in ("subject", "obj"):
                if str(candidate.get(field) or "").casefold() in {"it", "this", "that"}:
                    topic = self.session_topics.get(json.dumps([session_id, source_id]))
                    if not topic:
                        missing_reference = True
                    else:
                        candidate[field] = topic
            if missing_reference:
                candidate["kind"] = "clarify"
                candidate["extra"] = {"need": "referent", "text": text}
            semantic_key = json.dumps(
                {key: candidate.get(key) for key in ("kind", "relation", "subject", "obj", "extra")},
                sort_keys=True,
            ).casefold()
            if semantic_key not in grouped:
                grouped[semantic_key] = {**candidate, "construction_ids": []}
            merged = grouped[semantic_key]
            merged["evidence_ids"] = sorted(set(merged.get("evidence_ids", []))
                                           | set(candidate.get("evidence_ids", [])))
            cid = candidate.get("construction_id")
            if cid:
                merged["construction_ids"] = sorted(set(merged["construction_ids"]) | {cid})
                merged["origin"] = "acquired"
        return list(grouped.values())

    def teach_interpretation(self, utterance: str, meaning: dict, evidence_id: str,
                             source_id: str = "user") -> dict:
        return self.constructions.learn(utterance, meaning, evidence_id=evidence_id,
                                        source_id=source_id)

    def _finish_semantic(self, response: GenesisResponse, op: SemanticOp,
                         event: GenesisEvent, candidate: dict) -> GenesisResponse:
        response.derivation = {
            **response.derivation,
            "interpretation": {
                "origin": candidate.get("origin", "supplied_grammar"),
                "construction_ids": candidate.get("construction_ids", []),
                "evidence_ids": candidate.get("evidence_ids", []),
                "meaning": {"kind": op.kind, "relation": op.relation,
                            "subject": op.subject, "obj": op.obj},
            },
        }
        response.evidence_ids = list(dict.fromkeys(
            response.evidence_ids + candidate.get("evidence_ids", [])
        ))
        if op.subject and self.store.find_by_label(op.subject):
            self.session_topics[json.dumps([event.session_id, event.source_id])] = op.subject
        return response

    def handle_event(self, event: GenesisEvent) -> GenesisResponse:
        event.validate()
        if self.ops is not None:
            self.ops.ingest(event)
        if event.modality == "VISION":
            return self._handle_vision(event)
        if event.modality not in ("TEXT", "SPEECH", "CORRECTION"):
            return make_response(
                f"I received a {event.modality} event; that pathway is only partially connected.",
                uncertainty="unsupported_modality",
            )

        text = _norm(str(event.payload.get("text") or ""))
        if not text:
            return make_response("I did not receive any text.")

        # One generic supervision channel acquires wording from semantic pairs.
        # It is not a growing list of test-specific phrase replacements.
        confirmed = event.payload.get("confirmed_meaning")
        teaching_text = text
        pair = re.fullmatch(
            r'teach wording\s+("(?:\\.|[^"\\])*")\s+means\s+("(?:\\.|[^"\\])*")\.?',
            text, re.I,
        )
        if pair and confirmed is None:
            teaching_text, canonical = (json.loads(pair.group(i)) for i in (1, 2))
            canonical_op = parse_semantic(canonical)
            if canonical_op.kind not in {"teach", "query"} or canonical_op.relation == "STATEMENT":
                return make_response(
                    "Unknown meaning — teach it as a clear relation (subject, link, object).",
                    uncertainty="uninterpreted_teaching_meaning", evidence_ids=[event.event_id],
                )
            confirmed = {
                "kind": canonical_op.kind, "relation": canonical_op.relation,
                "subject": canonical_op.subject, "obj": canonical_op.obj,
                "extra": canonical_op.extra or {},
            }
        if confirmed is not None:
            meaning = normalize_meaning(confirmed)
            learned = self.teach_interpretation(
                teaching_text, meaning, event.event_id, event.source_id
            )
            op = SemanticOp(**meaning)
            op.extra = {**(op.extra or {}), "_session_id": event.session_id}
            response = (self._teach(op, event.event_id, event) if op.kind == "teach"
                        else self._query(op, event.event_id))
            response.derivation["interpretation_learning"] = learned
            note = ("I learned reusable wording from the confirmed examples. "
                    if learned["status"] == "construction_acquired" else
                    "I saved that wording example; another varied example can establish a reusable pattern. ")
            response.text = note + response.text
            return self._finish_semantic(
                response, op, event, {"origin": "confirmed_meaning", **learned}
            )

        # Multi-clause teach/query: handle each sentence so IS_A is not dropped
        # when followed by USED_FOR in the same utterance.
        clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+", text) if c.strip()]
        if len(clauses) > 1 and event.modality != "CORRECTION":
            parts = []
            concepts: list[str] = []
            evidence = [event.event_id]
            cognons: list[str] = []
            clause_responses: list[dict] = []
            for clause in clauses:
                sub = make_event(
                    modality=event.modality,
                    session_id=event.session_id,
                    source_id=event.source_id,
                    payload={"text": clause},
                    provenance={**(event.provenance or {}), "parent_event": event.event_id},
                    context=dict(getattr(event, "context", None) or {}),
                )
                resp = self.handle_event(sub)
                parts.append(resp.text)
                concepts.extend(resp.referenced_concepts or [])
                evidence.extend(resp.evidence_ids or [])
                cognons.extend(resp.cognon_ids or [])
                clause_responses.append(resp.to_dict())
            return make_response(
                " ".join(parts),
                referenced_concepts=list(dict.fromkeys(concepts)),
                evidence_ids=list(dict.fromkeys(evidence)),
                cognon_ids=list(dict.fromkeys(cognons)),
                uncertainty="partial" if any(r["uncertainty"] for r in clause_responses) else "",
                derivation={"clauses": clause_responses},
            )

        evidence_id = event.event_id
        is_correction = event.modality == "CORRECTION"
        # Unwrap actually/wrong/correction shells until a teach/query remains.
        for _ in range(4):
            parsed = parse_semantic(text)
            if parsed.kind == "correct":
                is_correction = True
                text = str((parsed.extra or {}).get("text") or "").strip()
                if not text:
                    break
                continue
            if parsed.kind == "feedback" and parsed.relation == "REJECT" and is_correction:
                # "wrong" alone during correction mode — ask for the real value
                return self._handle_feedback(parsed, evidence_id, event)
            break

        candidates = self.interpret(text, session_id=event.session_id, source_id=event.source_id)
        # Drop nested correct wrappers from interpret
        flat = []
        for c in candidates:
            if c.get("kind") == "correct":
                is_correction = True
                inner = str((c.get("extra") or {}).get("text") or "").strip()
                if inner:
                    flat.extend(self.interpret(inner, session_id=event.session_id, source_id=event.source_id))
                continue
            flat.append(c)
        candidates = flat or candidates
        if len(candidates) > 1:
            alternatives = [{"kind": c["kind"], "relation": c.get("relation"),
                             "subject": c.get("subject"), "obj": c.get("obj")} for c in candidates]
            return make_response(
                "I have competing interpretations of that wording. Which meaning did you intend?",
                uncertainty="ambiguous_interpretation", evidence_ids=[evidence_id],
                proposed_actions=[{"kind": "clarify_meaning", "alternatives": alternatives}],
                derivation={"interpretation_candidates": candidates},
            )
        candidate = candidates[0]
        op = SemanticOp(**{k: candidate.get(k) for k in ("kind", "relation", "subject", "obj", "extra")})
        op.extra = {**(op.extra or {}), "_session_id": event.session_id}
        if is_correction and op.kind == "teach":
            op.extra["replace"] = True
        # "wrong, it's blue" after asking about nova → correct nova's property
        focus = self._last_focus.get(event.session_id or "default")
        remnant = text.strip()
        needs_focus = is_correction and (
            op.kind in {"clarify", "correct"}
            or op.relation in {None, "STATEMENT"}
            or not op.subject
        )
        if needs_focus and focus and remnant:
            token = remnant.split()[0] if remnant else ""
            if " " not in remnant and token.lower() not in {"a", "an", "the", "it", "it's"}:
                op = SemanticOp(
                    "teach",
                    "HAS_PROPERTY",
                    focus,
                    remnant,
                    {"replace": True, "_session_id": event.session_id, "facet": "color"},
                )
            else:
                reframed = parse_semantic(f"{focus} is {remnant}")
                if reframed.kind == "teach" and reframed.relation != "STATEMENT":
                    op = reframed
                    op.extra = {**(op.extra or {}), "replace": True, "_session_id": event.session_id}

        if op.kind == "greet":
            return make_response(
                "Hello. What would you like to work on?"
            )

        if op.kind == "feedback":
            return self._handle_feedback(op, evidence_id, event)

        if op.kind == "meta":
            ask = (op.extra or {}).get("ask")
            if ask == "identity":
                return make_response("I am Genesis — a local mind that learns from what you teach.")
            if ask == "user_identity":
                return self._describe_user(evidence_id)
            if ask == "take":
                focus = None
                for sid in (
                    str((op.extra or {}).get("_session_id") or ""),
                    "conversation",
                    "default",
                    "prove2",
                ):
                    if sid and self._last_focus.get(sid):
                        focus = self._last_focus.get(sid)
                        break
                if not focus:
                    act = self.last_activation or {}
                    seeds = act.get("seeds") if isinstance(act, dict) else None
                    if isinstance(seeds, list) and seeds:
                        focus = seeds[0]
                if focus:
                    return self._think(str(focus), [str(focus)], evidence_id, f"what is {focus}")
                return make_response(
                    "I don't have a live topic yet — ask about something first, then ask for my take.",
                    uncertainty="missing_topic",
                )
            if ask == "recent":
                rels = self.store.active_relations()
                recent = rels[-3:] if rels else []
                if not recent:
                    return make_response("Nothing recent yet.")
                label_of = {
                    c.concept_id: (c.labels[0] if c.labels else c.concept_id)
                    for c in self.store.all_concepts()
                }
                bits = []
                for r in recent:
                    subj = label_of.get(r.subject_id, r.subject_id)
                    obj = label_of.get(r.object_value, r.object_value) if r.object_is_concept else r.object_value
                    bits.append(f"{subj} —{r.type}→ {obj}")
                return make_response("Recent: " + "; ".join(bits) + ".")
            snap = self.store.snapshot()
            mind_n = len(getattr(self.mind, "cognons", {}) or {})
            abs_n = len(getattr(self.mind, "library", {}) or {})
            if ask == "inventory":
                labels = [c["labels"][0] for c in snap["concepts"] if c.get("labels")][:20]
                return make_response(
                    f"{len(snap['concepts'])} concepts, {len(snap['relations'])} relations, "
                    f"{mind_n} Cognons, {abs_n} abstractions"
                    + (f" — {', '.join(labels)}" if labels else ".")
                )
            return make_response(
                f"{len(snap['concepts'])} concepts, {len(snap['relations'])} relations, "
                f"{mind_n} Cognons, {abs_n} abstractions.",
                referenced_concepts=[c["concept_id"] for c in snap["concepts"][:12]],
            )

        if op.kind == "think":
            terms = list((op.extra or {}).get("terms") or _focus_terms(text))
            focus = op.subject or (terms[0] if terms else text)
            return self._think(focus, terms, evidence_id, text)

        if op.kind == "teach":
            return self._finish_semantic(self._teach(op, evidence_id, event), op, event, candidate)
        if op.kind == "query":
            return self._finish_semantic(self._query(op, evidence_id), op, event, candidate)
        if op.kind == "clarify":
            need = (op.extra or {}).get("need")
            if need == "referent":
                return make_response("Which thing is lit?", uncertainty="missing_interpretation",
                                     evidence_ids=[evidence_id])
            terms = _focus_terms(text)
            return self._think(terms[0] if terms else text, terms, evidence_id, text)

        lower = text.lower()
        if lower.startswith("why ") or " why " in f" {lower}":
            terms = _focus_terms(text)
            return self._think(terms[0] if terms else text, terms, evidence_id, text)

        # Bare words / unparsed speech still fire the mind — never quiz filler.
        terms = _focus_terms(text)
        return self._think(terms[0] if terms else text, terms, evidence_id, text)

    def _teach(self, op, evidence_id: str, event: GenesisEvent) -> GenesisResponse:
        rel = op.relation
        if rel == "OWNED_BY" and not (op.extra or {}).get("_ordinary_relation"):
            kind = (op.extra or {}).get("kind") or "thing"
            replace = bool((op.extra or {}).get("replace"))
            return self._teach_owned(kind, op.subject, op.obj, evidence_id, event, replace,
                                     negated=bool((op.extra or {}).get("negated")))

        if rel == "NUMERIC_PAIR":
            return self._teach_numeric_pair(op, evidence_id)
        if rel == "NUMERIC_AFFINE":
            return self._teach_numeric_affine(op, evidence_id)
        if rel == "CREATE_DRAW":
            return self._create_drawing(op.subject or "", evidence_id)
        if rel == "CREATE_MUSIC":
            return self._create_music(op.subject or "", evidence_id)
        if rel == "STATEMENT":
            # Record raw statement as evidence on a session note concept
            c = self.store.ensure_labeled_concept("session_notes", evidence_id)
            r = Relation(
                relation_id="rel_" + str(uuid.uuid4())[:8],
                type="HAS_PROPERTY",
                subject_id=c.concept_id,
                object_value=str(op.obj),
                object_is_concept=False,
                context="user_statement",
                evidence_ids=[evidence_id],
                provenance={"source": "user_statement", "modality": event.modality, "not_independently_verified": True},
                uncertainty="user_supplied",
            )
            self.store.upsert_relation(r)
            return make_response(
                "Noted — teach me its meaning as a relation.",
                referenced_concepts=[c.concept_id],
                evidence_ids=[evidence_id],
                uncertainty="uninterpreted_note",
            )

        # Novel surface → acquire a relation KIND (not in RELATION_TYPES).
        if rel == "ACQUIRED_REL":
            return self._teach_acquired_relation(op, evidence_id, event)

        # Generic typed relation
        subject = op.subject or "unknown"
        obj = op.obj or "unknown"
        c = self.store.ensure_labeled_concept(subject, evidence_id)
        if rel in CONCEPT_OBJECT_TYPES or self.kinds.is_acquired_type(rel) or str(rel).startswith("Rel_"):
            obj_c = self.store.ensure_labeled_concept(obj, evidence_id)
            object_value, object_is_concept = obj_c.concept_id, True
        else:
            object_value, object_is_concept = obj, False

        negated = bool((op.extra or {}).get("negated"))
        changed: list[str] = []
        facet = str((op.extra or {}).get("facet") or "").lower()
        is_color = (
            facet == "color"
            or (not object_is_concept and str(obj).casefold() in self._COLOR_WORDS)
        )
        if is_color and not facet:
            facet = "color"
            op.extra = {**(op.extra or {}), "facet": "color"}
        # A denial of the same property should retire the positive claim (and vice versa).
        if rel == "HAS_PROPERTY":
            opposed = self.store.deactivate_relations(
                subject_id=c.concept_id,
                type="HAS_PROPERTY",
                evidence_id=evidence_id,
                object_value=object_value,
                source_id=event.source_id,
                negated=(not negated),
            )
            changed.extend(opposed)
            # Color is mutually exclusive: a new color retires other colors on this subject.
            if is_color and not negated:
                for existing in self.store.active_relations(
                    subject_id=c.concept_id, type="HAS_PROPERTY", include_negated=True
                ):
                    if existing.object_value == object_value:
                        continue
                    val = str(existing.object_value).casefold()
                    existing_facet = str((existing.provenance or {}).get("facet") or "").lower()
                    if existing_facet == "color" or val in self._COLOR_WORDS:
                        existing.active = False
                        existing.version += 1
                        existing.evidence_ids = list(existing.evidence_ids) + [evidence_id]
                        self.store.upsert_relation(existing)
                        changed.append(existing.relation_id)
        # Adding a property/use/cause is not permission to erase all other ones.
        # A correction replaces only the same source's scoped assertion.
        if (op.extra or {}).get("replace"):
            existing = [
                r for r in self.store.active_relations(
                    subject_id=c.concept_id, type=rel, include_negated=True
                ) if r.provenance.get("source_id") in {None, event.source_id}
            ]
            if is_color and rel == "HAS_PROPERTY":
                color_existing = [
                    r for r in existing
                    if str((r.provenance or {}).get("facet") or "").lower() == "color"
                    or str(r.object_value).casefold() in self._COLOR_WORDS
                ]
                for r in color_existing:
                    r.active = False
                    r.version += 1
                    r.evidence_ids = list(r.evidence_ids) + [evidence_id]
                    self.store.upsert_relation(r)
                    changed.append(r.relation_id)
            else:
                matching = [r for r in existing if r.object_value == object_value]
                if matching:
                    target = object_value
                elif negated:
                    target = object_value
                elif len({r.object_value for r in existing}) <= 1:
                    target = existing[0].object_value if existing else object_value
                else:
                    labels = [self.reasoner.label(r.object_value, r.object_is_concept) for r in existing]
                    return make_response(
                        f"Which existing {rel.lower().replace('_', ' ')} should I replace: "
                        + ", ".join(dict.fromkeys(labels)) + "?",
                        uncertainty="ambiguous_correction", evidence_ids=[evidence_id],
                        proposed_actions=[{"kind": "clarify_correction", "relation_ids": [
                            r.relation_id for r in existing]}],
                    )
                changed = self.store.deactivate_relations(
                    subject_id=c.concept_id, type=rel, evidence_id=evidence_id,
                    object_value=target, source_id=event.source_id,
                )

        # Avoid duplicate identical edges (esp. PART_OF re-teaches)
        for existing in self.store.active_relations(
            subject_id=c.concept_id, type=rel or "HAS_PROPERTY", include_negated=True
        ):
            if (existing.object_value == object_value and
                    existing.object_is_concept == object_is_concept and
                    existing.negated == negated and
                    existing.provenance.get("source_id") == event.source_id):
                if evidence_id not in existing.evidence_ids:
                    existing.evidence_ids.append(evidence_id)
                    existing.version += 1
                    self.store.upsert_relation(existing)
                support_phrase = {
                    "IS_A": "is a", "HAS_PROPERTY": "is/has", "PART_OF": "is part of",
                    "OWNED_BY": "belongs to", "LOCATED_IN": "is in", "USED_FOR": "is used for",
                    "CAUSES": "causes", "CAN": "can", "REQUIRES": "requires",
                    "ENABLES": "enables", "BEFORE": "comes before", "SAME_AS": "is the same as",
                    "MEANS": "means",
                }.get(existing.type, existing.type.lower().replace("_", " "))
                return make_response(
                    f"I already know that — {subject} "
                    f"{'does not ' if negated else ''}{support_phrase} {obj}.",
                    referenced_concepts=[c.concept_id],
                    evidence_ids=[evidence_id],
                    derivation={"relation_ids": [existing.relation_id]},
                )

        phrase = {
            "IS_A": "is a",
            "HAS_PROPERTY": "is/has",
            "PART_OF": "is part of",
            "OWNED_BY": "belongs to",
            "LOCATED_IN": "is in",
            "USED_FOR": "is used for",
            "CAUSES": "causes",
            "SAME_AS": "is the same as",
            "DIFFERENT_FROM": "differs from",
            "REQUIRES": "requires",
            "ENABLES": "enables",
            "BEFORE": "comes before",
            "CAN": "can",
            "MEANS": "means",
        }.get(rel or "", (rel or "relates to").lower().replace("_", " "))
        provenance = {
            "source": "user_statement",
            "source_id": event.source_id,
            "session_id": event.session_id,
            "modality": event.modality,
            "not_independently_verified": True,
        }
        if (op.extra or {}).get("facet"):
            provenance["facet"] = str((op.extra or {}).get("facet"))
        r = Relation(
            relation_id="rel_" + str(uuid.uuid4())[:8],
            type=rel if rel in {
                "IS_A", "HAS_PROPERTY", "PART_OF", "OWNED_BY", "LOCATED_IN",
                "USED_FOR", "CAUSES", "OBSERVED_WITH", "SAME_AS", "DIFFERENT_FROM",
                "HAS_LABEL", "NAMED", "REQUIRES", "ENABLES", "BEFORE", "CAN", "MEANS",
            } else "HAS_PROPERTY",
            subject_id=c.concept_id,
            object_value=object_value,
            object_is_concept=object_is_concept,
            context=rel or "",
            evidence_ids=[evidence_id],
            provenance=provenance,
            uncertainty="user_supplied",
            negated=negated,
        )
        self.store.upsert_relation(r)
        deny = "not " if negated else ""
        spoken = phrase
        if r.type == "IS_A" and not negated:
            article = "an" if obj[:1].lower() in "aeiou" else "a"
            spoken = f"is {article}"
        closed = self.activation.notice_teach(subject, r.type, obj)
        # Re-activate after teach so Knowing/Now show what just lit.
        lit = self.activation.activate(f"{subject} {obj}", [subject, obj])
        self.last_activation = lit.to_dict()
        gap_note = ""
        if closed:
            gap_note = f" Closed gap on {', '.join(closed)}."
        fired: list[str] = []
        if self.mind is not None and not negated:
            try:
                from .cognon_units import register_relation_experience, retire_hypothesis_cognons

                surface = (rel or r.type or "relates").replace("_", "-").casefold()
                # Keep programmed schema names as surfaces for Cognon labels.
                surface = {
                    "is_a": "isa", "has_property": "has", "part_of": "partof",
                    "located_in": "in", "used_for": "usedfor", "owned_by": "ownedby",
                }.get((rel or "").casefold(), surface)
                reg = register_relation_experience(
                    self.mind,
                    surface=surface,
                    a=subject,
                    b=obj,
                    kind_id=r.type,
                    evidence_id=evidence_id,
                    transitive=r.type in {"IS_A", "LOCATED_IN", "PART_OF", "BEFORE", "CAUSES"},
                    supporting_chains=0,
                )
                fired = list(reg.get("fired") or [])
                self.last_fired_cognons = fired
                retire_hypothesis_cognons(self.mind, {subject, obj, *closed})
            except Exception:
                fired = []
        return make_response(
            f"{'Updated' if changed else 'Got it'} — {subject} {deny}{spoken} {obj}.{gap_note}",
            referenced_concepts=[c.concept_id],
            evidence_ids=[evidence_id],
            cognon_ids=fired,
            derivation={"relation_ids": [r.relation_id], "retired_relation_ids": changed,
                        "origin": "user_statement", "gaps_closed": closed,
                        "activation": self.last_activation, "fired_cognons": fired},
        )

    def _create_drawing(self, label: str, evidence_id: str) -> GenesisResponse:
        """Execute a bounded renderer whose parameters come from the request or facts."""
        shapes = {"circle": "circle", "circles": "circle", "round": "circle",
                  "square": "square", "squares": "square", "rectangle": "rectangle",
                  "rectangles": "rectangle", "triangle": "triangle", "triangles": "triangle",
                  "line": "line", "lines": "line"}
        colours = {"red": "#e44a4a", "blue": "#4778d8", "green": "#3c9470",
                   "yellow": "#e0b52d", "orange": "#e58b3e", "purple": "#9262c4",
                   "pink": "#d56c9d", "black": "#20242a", "white": "#ffffff",
                   "grey": "#84909c", "gray": "#84909c"}
        numbers = dict(zip(("one", "two", "three", "four", "five", "six", "seven", "eight"), range(1, 9)))
        tokens = re.findall(r"[a-z]+|\d+", label.casefold())
        requested_shapes = {shapes[t] for t in tokens if t in shapes}
        requested_colours = {t for t in tokens if t in colours}
        counts = [int(t) if t.isdigit() else numbers[t] for t in tokens if t.isdigit() or t in numbers]
        count = counts[0] if len(counts) == 1 else 1
        traces: list[dict] = []
        found = self.store.find_by_label(label)
        if len(found) == 1:
            # A taught class/attribute can actually select a different primitive;
            # merely attaching the concept's name to a fixed circle cannot.
            requested_shapes = set()
            for shape in sorted(set(shapes.values())):
                answer = self.reasoner.query(label, "IS_A", shape)
                if answer["status"] == "yes":
                    requested_shapes.add(shape)
                    traces.append(answer["derivation"])
                elif answer["status"] == "conflict":
                    return make_response(f"The recorded shape of {label} is disputed. Correct it before I draw it.",
                                         uncertainty="conflicting_drawing_parameters")
            properties = self.reasoner.values(label, "HAS_PROPERTY")
            shape_props = {shapes[v.casefold()] for v in properties.get("values", []) if v.casefold() in shapes}
            requested_shapes |= shape_props
            requested_colours = {v.casefold() for v in properties.get("values", []) if v.casefold() in colours}
            if any(v.casefold() in shapes or v.casefold() in colours for v in properties.get("conflicts", [])):
                return make_response(f"The recorded appearance of {label} is disputed. Which description is right?",
                                     uncertainty="conflicting_drawing_parameters")
            if shape_props or requested_colours:
                traces.append(properties["derivation"])
        elif any(t not in shapes and t not in colours and t not in numbers and not t.isdigit()
                 and t not in {"a", "an", "the", "please"} for t in tokens):
            requested_shapes = set()
        if len(requested_shapes) != 1 or len(requested_colours) > 1 or len(counts) > 1:
            return make_response(
                f"I need a drawable description for {label or 'that'}: a circle, square, rectangle, triangle, or line, "
                "with one colour and a count. You can teach a named object its shape and colour, then ask me to draw it.",
                uncertainty="missing_or_ambiguous_drawing_parameters", evidence_ids=[evidence_id],
            )
        if not 1 <= count <= 8:
            return make_response("This drawing renderer accepts one to eight shapes at a time.",
                                 uncertainty="drawing_resource_bound")
        shape = next(iter(requested_shapes))
        colour = next(iter(requested_colours), "green")
        program = [{"op": "Colour", "value": colours[colour]}]
        for i in range(count):
            x, y = 120 + (i % 3) * 180, 110 + (i // 3) * 140
            if shape == "circle":
                program.append({"op": "Circle", "cx": x, "cy": y, "r": 40})
            elif shape in {"square", "rectangle"}:
                w, h = (80, 80) if shape == "square" else (110, 70)
                program.append({"op": "Rect", "x": x-w/2, "y": y-h/2, "w": w, "h": h})
            elif shape == "line":
                program.append({"op": "Line", "x1": x-50, "y1": y, "x2": x+50, "y2": y})
            else:
                points = [(x, y-45), (x+45, y+35), (x-45, y+35)]
                for a, b in zip(points, points[1:]+points[:1]):
                    program.append({"op": "Line", "x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1]})
        facts = sorted({e for t in traces for e in t.get("evidence_ids", [])})
        return make_response(
            f"I drew {count} {colour} {shape}{'s' if count > 1 else ''}. "
            + (f"The shape and colour use the recorded description of {label}." if traces
               else "The drawing follows your specified shape and colour."),
            proposed_actions=[{"kind": "drawing", "program": program}],
            referenced_concepts=[c.concept_id for c in found], evidence_ids=[evidence_id, *facts],
            derivation={"path": "bounded_drawing_renderer", "renderer": "supplied_primitives",
                        "parameter_origin": "acquired_relations" if traces else "user_request",
                        "parameters": {"shape": shape, "colour": colour, "count": count},
                        "defaults": [] if requested_colours else ["green colour"], "proofs": traces},
        )

    def _create_music(self, label: str, evidence_id: str) -> GenesisResponse:
        """A supplied note generator with observable tempo/direction/count control."""
        raw = label.casefold()
        found = self.store.find_by_label(label)
        proof: dict = {}
        properties: list[str] = []
        if len(found) == 1:
            answer = self.reasoner.values(label, "HAS_PROPERTY")
            if answer.get("conflicts"):
                return make_response(f"The musical description of {label} has conflicting properties. Which should I use?",
                                     uncertainty="conflicting_music_parameters")
            properties = answer.get("values", [])
            proof = answer["derivation"]
        descriptor = " ".join([raw, *properties])
        up = bool(re.search(r"\b(?:ascending|rising)\b", descriptor))
        down = bool(re.search(r"\b(?:descending|falling)\b", descriptor))
        slow = bool(re.search(r"\bslow\b", descriptor))
        fast = bool(re.search(r"\bfast\b", descriptor))
        tempo_match = re.search(r"\b(\d+)\s*bpm\b|\btempo\s*(\d+)\b", descriptor)
        count_match = re.search(r"\b(\d+)\s*notes?\b", descriptor)
        tempo = int(next(g for g in tempo_match.groups() if g)) if tempo_match else (72 if slow else 128 if fast else 96)
        count = int(count_match.group(1)) if count_match else 4
        known = {"simple", "melody", "song", "tune", "music", "theme", "notes", "note", "bpm", "tempo",
                 "ascending", "rising", "descending", "falling", "slow", "fast", "with", "at", "a", "an", "the"}
        if not found and any(t not in known for t in re.findall(r"[a-z]+", raw)):
            return make_response(
                f"I don't know how {label} should sound. Give a tempo, note count, and rising or falling direction, "
                "or teach those properties to the named tune.", uncertainty="missing_music_parameters",
            )
        if found and not (up or down or slow or fast or tempo_match or count_match):
            return make_response(f"I know {label}, but have no musical properties for it. Teach a tempo or direction first.",
                                 uncertainty="missing_music_parameters")
        if (up and down) or (slow and fast and tempo_match is None):
            return make_response("The music request specifies conflicting directions or speeds. Which one should I use?",
                                 uncertainty="conflicting_music_parameters")
        if not 40 <= tempo <= 200 or not 1 <= count <= 32:
            return make_response("This note generator accepts 1–32 notes at 40–200 bpm.", uncertainty="music_resource_bound")
        scale = [0, 2, 4, 7, 9]
        pitches = [60 + scale[i % len(scale)] + 12 * (i // len(scale)) for i in range(count)]
        # Stay in a bounded audible register even for the longest supported phrase.
        pitches = [min(96, p) for p in pitches]
        if down:
            pitches.reverse()
        notes = [{"pitch": pitch, "beats": 1} for pitch in pitches]
        sequence = {"tempo": tempo, "notes": notes, "label": label or "simple melody"}
        return make_response(
            f"Here is a {'falling' if down else 'rising'} {count}-note melody at {tempo} bpm, "
            + (f"using the recorded musical properties of {label}." if proof else "using the supplied note generator."),
            proposed_actions=[{"kind": "music", "sequence": sequence}],
            evidence_ids=[evidence_id, *proof.get("evidence_ids", [])],
            referenced_concepts=[c.concept_id for c in found],
            derivation={"path": "bounded_note_generator", "generator": "supplied_pentatonic_sequence",
                        "parameter_origin": "acquired_relations" if proof else "user_request",
                        "parameters": {"tempo": tempo, "count": count, "direction": "falling" if down else "rising"},
                        "defaults": {"tempo": tempo_match is None and not (slow or fast),
                                     "count": count_match is None, "direction": not (up or down)},
                        "proof": proof},
        )

    def _teach_owned(self, kind, name, owner, evidence_id, event, replace=False, negated=False):
        entity = self.store.ensure_labeled_concept(name, evidence_id)
        entity.properties = list({*(entity.properties or []), f"type:{kind.lower()}"})
        entity.version += 1
        self.store.upsert_concept(entity)
        result = self._teach(
            SemanticOp("teach", "OWNED_BY", name, owner,
                       {"replace": replace, "negated": negated, "_ordinary_relation": True}), evidence_id, event,
        )
        if result.uncertainty:
            return result
        for rid in result.derivation.get("relation_ids", []):
            rel = self.store.get_relation(rid)
            if rel:
                rel.context = f"kind={kind}"
                self.store.upsert_relation(rel)
        # A noun supplied in an ownership statement is an actual taxonomic
        # assertion and should participate in the same inference path.
        classification = self._teach(SemanticOp("teach", "IS_A", name, kind), evidence_id, event)
        result.derivation["classification_relation_ids"] = classification.derivation.get("relation_ids", [])
        owner_phrase = "your" if owner == "user" else "your friend's" if owner == "friend" else f"{owner}'s"
        result.text = f"{'Updated' if replace else 'Recorded'}: {name} is {'not ' if negated else ''}{owner_phrase} {kind}, according to what you told me."
        return result

    def _teach_numeric_pair(self, op, evidence_id: str) -> GenesisResponse:
        if self.mind is None:
            return make_response("Numeric learning isn't connected.", uncertainty="infra")
        ex = op.extra or {}
        context_key, xname, yname = self._numeric_context(op)
        x, y = numeric(ex["x"]), numeric(ex["y"])
        prediction_id = self._numeric_pending.pop((context_key, str(x)), None)
        outcome_delta = None
        feedback_prefix = ""
        if prediction_id:
            # Only a prediction from an earlier turn is prospective. The y in
            # this teaching message has already been revealed to this runtime.
            outcome_delta = self.mind.observe_outcome(prediction_id, y)
            self.store.conn.execute(
                "DELETE FROM language_numeric_pending "
                "WHERE context_key=? AND input_value=? AND prediction_id=?",
                (context_key, str(x), prediction_id),
            )
            session_id = str(ex.get("_session_id") or "default")
            self._last_prediction.pop(session_id, None)
            residual = outcome_delta.get("residual")
            if residual == 0:
                feedback_prefix = "Right — prediction confirmed. "
            else:
                feedback_prefix = (
                    f"Wrong — I predicted something else, outcome was {yname}={y}. "
                    "That rule is demoted to a hypothesis. "
                )
                # Drop the dead binding so later asks do not keep a failed program.
                self.store.conn.execute(
                    "DELETE FROM language_numeric_bindings WHERE context_key=?",
                    (context_key,),
                )
        rows = self.store.conn.execute(
            "SELECT evidence_id,payload FROM language_numeric_examples WHERE context_key=?",
            (context_key,),
        ).fetchall()
        records = [(eid, json.loads(payload)) for eid, payload in rows]
        if ex.get("replace") or (outcome_delta and outcome_delta.get("residual") not in (None, 0)):
            for old_eid, record in records:
                if (record.get("active", True) and numeric(record["x"]) == x
                        and numeric(record["y"]) != y):
                    record.update(active=False, superseded_by=evidence_id)
                    self.store.conn.execute(
                        "UPDATE language_numeric_examples SET payload=? WHERE evidence_id=?",
                        (json.dumps(record), old_eid),
                    )
        record = {"x": str(x), "y": str(y), "active": True, "origin": "user_supplied_example"}
        self.store.conn.execute("INSERT INTO language_numeric_examples VALUES (?,?,?)",
                                (evidence_id, context_key, json.dumps(record)))
        # Reload after possible supersede
        rows = self.store.conn.execute(
            "SELECT evidence_id,payload FROM language_numeric_examples WHERE context_key=?",
            (context_key,),
        ).fetchall()
        records = [(eid, json.loads(payload)) for eid, payload in rows]
        active = [(eid, r) for eid, r in records if r.get("active", True)]
        by_x: dict[Fraction, set[Fraction]] = {}
        for _, r in active:
            by_x.setdefault(numeric(r["x"]), set()).add(numeric(r["y"]))
        conflicting = [value for value, outcomes in by_x.items() if len(outcomes) > 1]
        if conflicting:
            chosen = self._selected_numeric(op)
            if chosen:
                chosen.status = "restricted"
                chosen.contradicting_evidence.append(evidence_id)
                chosen.version += 1
                self.mind._persist_cognon(chosen)
            return make_response(
                feedback_prefix +
                "These examples give different outputs for the same input. Is one a correction, "
                "or do they belong to different contexts? I kept both observations.",
                uncertainty="conflicting_examples", evidence_ids=[eid for eid, _ in active],
                prediction_id=prediction_id,
                derivation={"outcome_delta": outcome_delta},
            )
        if len(by_x) < 2:
            return make_response(
                feedback_prefix +
                f"Recorded {xname}={x} → {yname}={y}. Give another distinct input and output "
                "so I can compare possible relationships.", evidence_ids=[evidence_id],
                prediction_id=prediction_id,
                derivation={"outcome_delta": outcome_delta},
            )
        if len(by_x) > 64:
            return make_response(
                feedback_prefix +
                "This task has reached its bounded example budget; start a new "
                "named conversation to investigate another context.",
                uncertainty="example_budget", evidence_ids=[evidence_id],
                derivation={"outcome_delta": outcome_delta},
            )
        observations = [({xname: value}, next(iter(outcomes)))
                        for value, outcomes in sorted(by_x.items())]
        result = self.mind.learn_from_pairs(
            observations, [xname], evidence_tag=evidence_id, max_seconds=4.0,
            domain_id="conversation:" + context_key,
        )
        best, cid = result.get("best") or {}, result.get("cognon_id")
        if not best or not cid:
            return make_response(
                feedback_prefix +
                "I haven't found a consistent rule within the search budget yet. "
                "Give another distinguishing example so I can figure it out.",
                uncertainty="discovery_failed", evidence_ids=[evidence_id],
                prediction_id=prediction_id,
                derivation={"outcome_delta": outcome_delta, "context_key": context_key},
            )
        self._bind_numeric(context_key, cid)
        self._last_numeric_cognon_id = cid
        revise_note = " Revised rule after feedback." if feedback_prefix.startswith("Wrong") else ""
        return make_response(
            feedback_prefix +
            f"A candidate rule is {best.get('expression')}. It fits the examples within "
            f"the searched family; a new example can test it.{revise_note}",
            cognon_ids=[cid], evidence_ids=[eid for eid, _ in active],
            prediction_id=prediction_id,
            derivation={"uses_library": best.get("uses_library", []),
                        "candidates_evaluated": result.get("candidates_evaluated"),
                        "outcome_delta": outcome_delta,
                        "context_key": context_key,
                        "prospective_prediction": prediction_id is not None},
        )

    def _teach_numeric_affine(self, op, evidence_id: str) -> GenesisResponse:
        if self.mind is None:
            return make_response("Numeric learning path is not wired (no Mind).", uncertainty="infra")
        from .cognon import ast_to_string
        from .unit import make_cognon

        ex = op.extra or {}
        a, b = numeric(ex["a"]), numeric(ex["b"])
        context_key, xname, yname = self._numeric_context(op)
        # Known affine: install directly (no search) so large libraries cannot time out
        var = {"op": "VARIABLE", "name": xname}
        if a == 1 and b == 0:
            ast = var
        elif a == 1:
            ast = {"op": "ADD", "args": [var, {"op": "CONSTANT", "value": str(b)}]}
        elif b == 0:
            ast = {"op": "MULTIPLY", "args": [var, {"op": "CONSTANT", "value": str(a)}]}
        else:
            ast = {
                "op": "ADD",
                "args": [
                    {"op": "MULTIPLY", "args": [var, {"op": "CONSTANT", "value": str(a)}]},
                    {"op": "CONSTANT", "value": str(b)},
                ],
            }
        c = make_cognon(
            expression=ast,
            inputs=[(xname, "rational")],
            outputs=[(yname, "rational")],
            origin="mathematically_derived",
            evidence=[evidence_id],
            cost=3.0,
        )
        c.applicability["domain_id"] = "conversation:" + context_key
        c.applicability["source"] = "user_supplied_formula"
        c.uncertainty_model = "conditional_on_user_supplied_formula"
        c = self.mind.register_cognon(c)
        self._bind_numeric(context_key, c.id)
        self._last_numeric_cognon_id = c.id
        return make_response(
            f"Recorded the rule you supplied: {yname} = {ast_to_string(ast)}.",
            cognon_ids=[c.id],
            evidence_ids=[evidence_id],
            derivation={"context_key": context_key, "origin": "user_supplied_formula"},
        )

    def _teach_acquired_relation(self, op, evidence_id: str, event: GenesisEvent) -> GenesisResponse:
        """Experience a novel relation surface; may induce a new KIND + properties."""
        surface = str((op.extra or {}).get("surface") or op.relation or "").strip().casefold()
        if not surface or surface in RELATION_TYPES or surface == "acquired_rel":
            return make_response(
                "Need a novel relation word that is not already programmed.",
                evidence_ids=[evidence_id],
                uncertainty="missing",
            )
        subject = op.subject or "unknown"
        obj = op.obj or "unknown"
        sub_c = self.store.ensure_labeled_concept(subject, evidence_id)
        obj_c = self.store.ensure_labeled_concept(obj, evidence_id)
        observed = self.kinds.observe_edge(
            surface=surface,
            subject_id=sub_c.concept_id,
            object_id=obj_c.concept_id,
            evidence_id=evidence_id,
        )
        self.store.allow_acquired_types({observed["kind_id"]})
        rel = Relation(
            relation_id="rel_" + str(uuid.uuid4())[:8],
            type=observed["kind_id"],
            subject_id=sub_c.concept_id,
            object_value=obj_c.concept_id,
            object_is_concept=True,
            context="acquired_relation_kind",
            evidence_ids=[evidence_id],
            provenance={
                "source": "experience",
                "surface": surface,
                "kind_id": observed["kind_id"],
                "modality": event.modality,
                "was_preprogrammed_type": False,
            },
            uncertainty="user_supplied",
        )
        self.store.upsert_relation(rel)
        fired: list[str] = []
        if self.mind is not None:
            try:
                from .cognon_units import register_relation_experience

                reg = register_relation_experience(
                    self.mind,
                    surface=surface,
                    a=subject,
                    b=obj,
                    kind_id=observed["kind_id"],
                    evidence_id=evidence_id,
                    transitive=bool(observed.get("transitive")),
                    supporting_chains=int(observed.get("supporting_chains") or 0),
                )
                fired = list(reg.get("fired") or [])
                self.last_fired_cognons = fired
            except Exception:
                fired = []
        induced = observed.get("induced")
        if induced and induced.get("induced"):
            text = (
                f"Acquired relation kind '{surface}' ({observed['kind_id']}) and induced "
                f"transitivity from {observed['supporting_chains']} completed chains."
            )
        elif observed.get("transitive"):
            text = f"Got it — {subject} {surface} {obj} (acquired kind {observed['kind_id']}; transitive)."
        else:
            text = f"Got it — {subject} {surface} {obj} (acquired kind {observed['kind_id']})."
        if fired:
            text += f" Units lit: {', '.join(fired[:3])}."
        return make_response(
            text,
            referenced_concepts=[sub_c.concept_id, obj_c.concept_id],
            evidence_ids=[evidence_id],
            uncertainty="acquired_relation_kind",
            derivation={
                "path": "acquired_relation_kind",
                "kind": observed,
                "relation_id": rel.relation_id,
                "fired_cognons": fired,
            },
        )

    def _query(self, op, evidence_id: str) -> GenesisResponse:
        rel = op.relation
        if rel == "ACQUIRED_REL" or self.kinds.is_acquired_type(rel) or str(rel).startswith("Rel_"):
            surface = str((op.extra or {}).get("surface") or "")
            kind = self.kinds.by_surface(surface) if surface else self.kinds.get(rel)
            if kind is None and surface:
                return make_response(
                    f"No acquired relation kind for '{surface}' yet.",
                    evidence_ids=[evidence_id],
                    uncertainty="missing",
                    derivation={"path": "acquired_relation_kind", "status": "unknown_kind"},
                )
            kind_id = kind.kind_id if kind else rel
            surf = surface or (kind.surface if kind else "")
            # Causal path: answer from Cognon fabric (not ConceptStore + paint).
            if self.mind is not None and surf:
                try:
                    from .cognon_units import reason_relation

                    allow_t = bool(getattr(self.kinds, "allow_induce", True))
                    judged = reason_relation(
                        self.mind,
                        surface=surf,
                        a=op.subject or "",
                        b=op.obj or "",
                        allow_transitivity=allow_t,
                    )
                    self.last_fired_cognons = list(judged.get("fired") or [])
                    status = judged.get("status") or "unknown"
                    statement = f"{op.subject} {surf} {op.obj}"
                    if status == "yes":
                        via = "cognon path" if "cognon_path_eval" in (judged.get("rules") or []) else "edge Cognon"
                        text = (
                            f"Yes — {statement}, via {via} "
                            f"({', '.join(judged.get('fired') or [])})."
                        )
                    else:
                        text = (
                            f"I don't have Cognon structure to say whether {statement}."
                        )
                    return make_response(
                        text,
                        evidence_ids=[evidence_id] if evidence_id else [],
                        cognon_ids=list(judged.get("fired") or []),
                        uncertainty="" if status == "yes" else "unknown",
                        derivation={
                            "path": "cognon_units_reason",
                            "status": status,
                            "rules": judged.get("rules") or [],
                            "fired_cognons": judged.get("fired") or [],
                            "cognon_path": judged.get("path") or [],
                            "reason": judged.get("reason"),
                            "kind_cognon_id": judged.get("kind_cognon_id"),
                            "transitive": judged.get("transitive"),
                            "query": {
                                "subject": op.subject,
                                "relation": kind_id,
                                "surface": surf,
                                "object": op.obj,
                            },
                        },
                    )
                except Exception:
                    pass
            # Fallback only if Cognon reasoner unavailable.
            resp = self.query_relation(op.subject, kind_id, op.obj, evidence_id=evidence_id)
            return resp
        if rel in {
            "LOCATED_IN", "BEFORE", "USED_FOR",
            "REQUIRES", "ENABLES", "PART_OF", "SAME_AS", "DIFFERENT_FROM", "CAUSES",
        }:
            return self.query_relation(op.subject, rel, op.obj, evidence_id=evidence_id)
        # IS_A / HAS_PROPERTY / CAN / LIST_* use dedicated human-phrased handlers below.
        if rel == "NUMERIC_PRED":
            return self._query_numeric(op, evidence_id)
        if rel == "NUMERIC_INVERSE":
            return self._query_numeric_inverse(op, evidence_id)
        if rel == "NAMED":
            kind = (op.extra or {}).get("kind") or "thing"
            owner = (op.extra or {}).get("owner") or "user"
            return self._query_name(kind, owner, evidence_id)
        if rel == "OWNED_BY":
            return self._query_owner(op.subject, evidence_id)
        if rel == "USED_FOR":
            return self._query_used_for(op.subject, evidence_id)
        if rel == "REQUIRES":
            return self._query_requires(op.subject, evidence_id)
        if rel == "ENABLES":
            return self._query_enables(op.subject, evidence_id)
        if rel == "CAN":
            return self._query_can(op.subject, op.obj, evidence_id)
        if rel == "LIST_CAN":
            return self._list_can(op.subject, evidence_id)
        if rel == "BEFORE":
            return self._query_before(op.subject, op.obj, evidence_id)
        if rel == "CAUSES":
            return self._query_causes(op.subject, evidence_id, direction="forward")
        if rel == "CAUSED_BY":
            return self._query_causes(op.subject, evidence_id, direction="backward")
        if rel == "RESEARCH":
            return self._query_research(op.subject, evidence_id,
                                        session_id=(op.extra or {}).get("_session_id", "conversation"))
        if rel == "LOCATED_IN":
            return self._query_located(op.subject, op.obj, evidence_id)
        if rel == "IS_A":
            return self._query_isa(op.subject, op.obj, evidence_id)
        if rel == "LIST_IS_A":
            return self._list_isa(op.obj, evidence_id)
        if rel == "HAS_PROPERTY":
            return self._query_has_property(op.subject, op.obj, evidence_id)
        if rel == "LIST_PROPERTIES":
            return self._list_properties(op.subject, evidence_id)
        if rel == "COLOR_OF":
            if op.subject:
                self._last_focus[str((op.extra or {}).get("_session_id") or "default")] = op.subject
            return self._query_color_of(op.subject, evidence_id)
        if rel == "MEANS":
            return self._query_means(op.subject, evidence_id)
        if rel == "DESCRIBE":
            if op.subject:
                self._last_focus[str((op.extra or {}).get("_session_id") or "default")] = op.subject
            # Prefer activation fire over flat describe — mind lights related structure.
            return self._think(op.subject, [op.subject], evidence_id, f"what is {op.subject}")
        if rel == "COMPARE":
            return self._compare(op.subject, op.obj, evidence_id)
        if rel == "PART_OF":
            return self._query_part_of(op.subject, evidence_id)
        if rel == "HAS_PART":
            return self._query_has_part(op.subject, evidence_id)
        if rel == "PARTS_OF":
            return self._query_parts_of(op.subject, evidence_id)
        if rel == "SAME_AS":
            return self._query_same_as(op.subject, op.obj, evidence_id)
        if rel == "INVESTIGATE":
            return self._investigate(op, evidence_id)
        return make_response("I do not support that query form yet.")

    def query_relation(self, subject: str, relation: str, obj: str | None = None,
                       *, evidence_id: str = "") -> GenesisResponse:
        result = self.reasoner.query(subject or "", relation, obj)
        status = result["status"]
        derivation = {**result.get("derivation", {}), "status": status,
                      "query": {"subject": subject, "relation": relation, "object": obj}}
        evidence = list(derivation.get("evidence_ids", []))
        if evidence_id:
            derivation["question_event_id"] = evidence_id
        phrases = {
            "IS_A": "is a", "LOCATED_IN": "is inside", "HAS_PROPERTY": "has property",
            "CAN": "can", "BEFORE": "is before", "USED_FOR": "is used for",
            "REQUIRES": "requires", "ENABLES": "enables", "PART_OF": "is part of",
            "SAME_AS": "is the same as", "DIFFERENT_FROM": "is different from",
            "CAUSES": "causes",
        }
        kind = self.kinds.get(relation) if self.kinds else None
        phrase = (
            kind.surface if kind else
            phrases.get(relation, relation.lower().replace("_", " "))
        )
        if obj is not None:
            statement = f"{subject} {phrase} {obj}"
            if status == "yes":
                text = f"Yes — {statement}, according to the recorded evidence."
            elif status == "no":
                text = f"No — the recorded evidence explicitly denies that {statement}."
            elif status == "conflict":
                text = f"I have conflicting evidence about whether {statement}. Which claim should be corrected?"
            else:
                text = f"I don't have enough evidence to say whether {statement}."
        else:
            values = result.get("values", [])
            if values:
                text = f"{subject} {phrase} {', '.join(values)}, according to the recorded evidence."
                if result.get("conflicts"):
                    text += " Conflicting claims also concern: " + ", ".join(result["conflicts"]) + "."
            elif status == "conflict":
                text = "I have conflicting claims: " + ", ".join(result.get("conflicts", [])) + "."
            else:
                text = f"I don't have a supported {relation.lower().replace('_', ' ')} answer for {subject} yet."
        return make_response(
            text, uncertainty=status if status in {"unknown", "conflict"} else "",
            evidence_ids=evidence, referenced_concepts=result.get("referenced_concepts", []),
            derivation=derivation,
        )

    def _investigate(self, op, evidence_id: str) -> GenesisResponse:
        """Scientific stance: known / missing / competing / distinguishing — not fake certainty."""
        snap = self.store.snapshot()
        mind_n = len(getattr(self.mind, "cognons", {}) or {})
        text = (op.extra or {}).get("text") or ""
        # Competing explanations: only concepts named in the prompt, else default H1/H2
        competing: list[str] = []
        tokens = {t.strip(".,?!").lower() for t in text.split() if len(t.strip(".,?!")) > 2}
        stop = {"what", "why", "how", "does", "would", "know", "appear", "the", "and", "for", "with"}
        for c in self.store.all_concepts():
            for lab in c.labels:
                if lab.lower() in tokens and lab.lower() not in stop:
                    for r in self.store.active_relations(subject_id=c.concept_id):
                        competing.append(f"{lab}:{r.type}:{r.object_value}")
        competing = list(dict.fromkeys(competing))[:4]
        if len(competing) < 2:
            competing = [
                "H1: mechanism from acquired Cognons/relations",
                "H2: coincidence / wrong scope / missing variable",
            ]
        # A question may propose an investigation, but proposed explanations are
        # not observations or newly acquired facts. Keep this operation read-only.
        distinguishing = (
            "Run an intervention where H1 and H2 disagree on the next observation; "
            "commit a prediction before seeing the outcome; retire the loser."
        )
        return make_response(
            "Investigation stance (not a solved science claim):\n"
            f"- Known: {len(snap['concepts'])} concepts, {len(snap['relations'])} relations, "
            f"{mind_n} mind Cognons from evidence.\n"
            f"- Competing explanations ({len(competing)}): " + "; ".join(competing[:4]) + "\n"
            f"- Distinguishing evidence: {distinguishing}\n"
            "- Missing: concrete phenomenon, permitted observations, failed-prediction criterion.\n"
            f"- Your prompt: {text[:180]}",
            evidence_ids=[evidence_id],
            referenced_concepts=[],
            uncertainty="investigation_frame",
            proposed_actions=[
                {"kind": "request", "need": "specific_phenomenon"},
                {"kind": "request", "need": "distinguishing_observation"},
                {"kind": "hypotheses", "items": competing[:4]},
                {"kind": "protocol", "step": "predict_before_outcome"},
            ],
        )
    def _query_numeric(self, op, evidence_id: str) -> GenesisResponse:
        chosen = self._selected_numeric(op)
        context_key, xname, yname = self._numeric_context(op)
        x = numeric((op.extra or {})["x"])
        inverse = SemanticOp("query", "NUMERIC_INVERSE", yname, xname, {
            "xname": yname, "yname": xname, "y": str(x),
            "_session_id": (op.extra or {}).get("_session_id", "default"),
        })
        inverse_key, _, _ = self._numeric_context(inverse)
        reverse_binding = self.store.conn.execute(
            "SELECT cognon_id FROM language_numeric_bindings WHERE context_key=?", (inverse_key,)
        ).fetchone()
        if reverse_binding and self._selected_numeric(inverse) is not None:
            if chosen is not None:
                return make_response("Both directions have taught rules in this conversation. Specify which rule to use.",
                                     uncertainty="ambiguous_numeric_direction")
            return self._query_numeric_inverse(inverse, evidence_id)
        if chosen is None:
            return make_response("I don't have a unique supported rule for these variables in this "
                                 "conversation. Teach the rule or give a few examples first.",
                                 uncertainty="missing_or_ambiguous_numeric_context",
                                 evidence_ids=[evidence_id])
        details = self.mind.prediction_details(chosen.id, {xname: x})
        if details.get("status") != "ok":
            return make_response("The surviving rules disagree on that input. Another distinguishing "
                                 "example is needed before I can give a supported answer.",
                                 uncertainty="underdetermined", cognon_ids=[chosen.id],
                                 evidence_ids=chosen.supporting_evidence,
                                 derivation=details.get("trace", {}))
        rec = self.mind.commit_prediction(chosen.id, {xname: x})
        self.store.conn.execute(
            "INSERT INTO language_numeric_pending VALUES (?,?,?) "
            "ON CONFLICT(context_key,input_value) DO UPDATE SET prediction_id=excluded.prediction_id",
            (context_key, str(x), rec.prediction_id),
        )
        self._numeric_pending[(context_key, str(x))] = rec.prediction_id
        self._pending_numeric_pred = rec.prediction_id
        session_id = str((op.extra or {}).get("_session_id") or "default")
        self._last_prediction[session_id] = {
            "context_key": context_key,
            "x": str(x),
            "y_pred": str(rec.predicted),
            "prediction_id": rec.prediction_id,
            "xname": xname,
            "yname": yname,
            "cognon_id": chosen.id,
        }
        self.last_fired_cognons = [chosen.id]
        self._last_numeric_cognon_id = chosen.id
        return make_response(
            f"{yname} = {rec.predicted}, using Cognon {chosen.id} "
            f"({chosen.applicability.get('expr')}). "
            "Say 'correct' if that is right, or give the real value if I am wrong.",
            cognon_ids=[chosen.id], evidence_ids=chosen.supporting_evidence,
            prediction_id=rec.prediction_id,
            derivation={**details.get("trace", {}), "context_key": context_key,
                        "committed_before_outcome": True, "bindings": {xname: str(x)},
                        "fired_cognons": [chosen.id], "path": "cognon_units_numeric"},
        )

    def _query_numeric_inverse(self, op, evidence_id: str) -> GenesisResponse:
        if self.mind is None or not self.mind.cognons:
            return make_response("I have no acquired numeric Cognons yet.", uncertainty="missing")
        ex = op.extra or {}
        xname = ex.get("xname") or op.subject or "v"
        y_target = numeric(ex["y"])
        chosen = self._selected_numeric(op)
        if chosen is None:
            return make_response("I need a unique supported rule in this conversation before I can "
                                 "invert it.", uncertainty="missing_or_ambiguous_numeric_context")
        inv = self.mind.invert(chosen.id, y_target, {})
        if inv.get("status") in {"unique", "candidate"} and inv.get("value") is not None:
            return make_response(
                f"{xname} = {inv['value']} is a solution within the searched domain "
                f"for {chosen.applicability.get('expr')} at output {y_target}.",
                cognon_ids=[chosen.id],
                evidence_ids=chosen.supporting_evidence,
                derivation={"inversion": inv, "cognon_id": chosen.id},
            )
        if inv.get("status") == "multiple" and inv.get("values"):
            return make_response(
                f"The searched domain contains several solutions: {', '.join(map(str, inv['values']))}. "
                f"They satisfy {chosen.applicability.get('expr')} at output {y_target}.",
                cognon_ids=[chosen.id],
                evidence_ids=chosen.supporting_evidence,
                uncertainty="multiple_solutions_in_searched_domain",
                derivation={"inversion": inv, "cognon_id": chosen.id},
            )
        return make_response(
            f"I could not invert {chosen.applicability.get('expr')} for y={y_target} yet "
            f"(status={inv.get('status')}).",
            uncertainty="inverse_failed",
            cognon_ids=[chosen.id],
            evidence_ids=[evidence_id],
        )

    def _handle_feedback(self, op, evidence_id: str, event: GenesisEvent) -> GenesisResponse:
        """Resolve the last open prediction with an explicit correct/wrong signal."""
        session_id = event.session_id or "default"
        pending = self._last_prediction.get(session_id)
        if not pending:
            return make_response(
                "I do not have an open prediction to mark right or wrong. "
                "Ask a question first, then say 'correct' or give the real answer.",
                uncertainty="no_open_prediction",
                evidence_ids=[evidence_id],
            )
        xname, yname = pending["xname"], pending["yname"]
        x = pending["x"]
        if op.relation == "CONFIRM":
            # Confirm by teaching the predicted outcome as ground truth.
            teach_op = SemanticOp(
                "teach",
                "NUMERIC_PAIR",
                xname,
                yname,
                {
                    "x": x,
                    "y": pending["y_pred"],
                    "xname": xname,
                    "yname": yname,
                    "_session_id": session_id,
                },
            )
            return self._teach_numeric_pair(teach_op, evidence_id)
        # REJECT without a replacement answer
        return make_response(
            f"Marked wrong. What is the real value of {yname} when {xname} is {x}? "
            f"Tell me e.g. 'when {xname} is {x}, {yname} is …' or 'wrong, it's …'.",
            uncertainty="awaiting_correction",
            evidence_ids=[evidence_id],
            prediction_id=pending.get("prediction_id"),
            derivation={"open_prediction": pending},
        )

    def _query_has_property(self, subject, prop, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(subject or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {subject} is.",
                uncertainty="missing",
            )
        target = (prop or "").strip().lower()
        # Walk subject + IS_A parents for HAS_PROPERTY (including denials)
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for r in self.store.active_relations(
                subject_id=cur, type="HAS_PROPERTY", include_negated=True
            ):
                val = str(r.object_value).lower()
                if not (val == target or target in val.split()):
                    continue
                src = next(
                    (c.labels[0] for c in self.store.all_concepts() if c.concept_id == cur),
                    cur,
                )
                note = "" if cur == found[0].concept_id else f" (via {src})"
                if r.negated:
                    return make_response(
                        f"No — recorded that {subject} is not/has not {prop}{note}.",
                        referenced_concepts=[found[0].concept_id],
                        evidence_ids=[evidence_id],
                    )
                return make_response(
                    f"Yes — recorded that {subject} is/has {prop}{note}.",
                    referenced_concepts=[found[0].concept_id],
                    evidence_ids=[evidence_id],
                )
            # Prefer walking parents only after checking local denials/claims.
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        return make_response(
            f"No — {subject} is not recorded as {prop}.",
            uncertainty="missing",
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _list_properties(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {label} is.",
                uncertainty="missing",
            )
        props = []
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for r in self.store.active_relations(subject_id=cur, type="HAS_PROPERTY"):
                props.append(str(r.object_value))
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        props = list(dict.fromkeys(props))
        if not props:
            return make_response(
                f"I know {label}, but no properties yet.",
                uncertainty="missing",
                referenced_concepts=[found[0].concept_id],
            )
        return make_response(
            f"{label} is/has: {', '.join(props)}.",
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    _COLOR_WORDS = {
        "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
        "black", "white", "grey", "gray", "cyan", "magenta", "gold", "silver",
        "violet", "indigo", "teal", "maroon", "beige", "tan", "navy", "crimson",
        "scarlet", "azure", "turquoise", "lavender", "olive", "coral", "ivory",
    }

    def _query_color_of(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {label} is.",
                uncertainty="missing",
            )
        colors: list[str] = []
        queue = [found[0].concept_id]
        seen: set[str] = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for r in self.store.active_relations(subject_id=cur, type="HAS_PROPERTY"):
                val = str(r.object_value).strip()
                facet = str((r.provenance or {}).get("facet") or "").lower()
                if facet == "color" or val.casefold() in self._COLOR_WORDS:
                    colors.append(val)
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        colors = list(dict.fromkeys(colors))
        if not colors:
            return make_response(
                f"Unknown color for {label}.",
                uncertainty="missing",
                referenced_concepts=[found[0].concept_id],
                evidence_ids=[evidence_id],
            )
        # Color is mutually exclusive — keep the latest recorded color only.
        return make_response(
            f"{label} is {colors[-1]}.",
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _query_requires(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {label} is.",
                uncertainty="missing",
            )
        # Direct REQUIRES, else inherit along IS_A
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            reqs = self.store.active_relations(subject_id=cur, type="REQUIRES")
            if reqs:
                names = []
                for r in reqs:
                    if r.object_is_concept:
                        oc = self.store.get_concept(r.object_value)
                        names.append(oc.labels[0] if oc and oc.labels else r.object_value)
                    else:
                        names.append(str(r.object_value))
                src = next(
                    (c.labels[0] for c in self.store.all_concepts() if c.concept_id == cur),
                    cur,
                )
                note = "" if cur == found[0].concept_id else f" (inherited via IS_A from {src})"
                return make_response(
                    f"{label} requires {', '.join(names)}{note}.",
                    referenced_concepts=[found[0].concept_id],
                    evidence_ids=[evidence_id],
                )
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        return make_response(
            f"I have no REQUIRES relation recorded for {label}.",
            uncertainty="missing",
            referenced_concepts=[found[0].concept_id],
        )

    def _query_enables(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {label} is.",
                uncertainty="missing",
            )
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            rels = self.store.active_relations(subject_id=cur, type="ENABLES")
            if rels:
                names = []
                for r in rels:
                    if r.object_is_concept:
                        oc = self.store.get_concept(r.object_value)
                        names.append(oc.labels[0] if oc and oc.labels else r.object_value)
                    else:
                        names.append(str(r.object_value))
                src = next(
                    (c.labels[0] for c in self.store.all_concepts() if c.concept_id == cur),
                    cur,
                )
                note = "" if cur == found[0].concept_id else f" (inherited via IS_A from {src})"
                return make_response(
                    f"{label} enables {', '.join(names)}{note}.",
                    referenced_concepts=[found[0].concept_id],
                    evidence_ids=[evidence_id],
                )
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        return make_response(
            f"I have no ENABLES relation recorded for {label}.",
            uncertainty="missing",
            referenced_concepts=[found[0].concept_id],
        )

    def _query_can(self, subject, ability, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(subject or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {subject} is.",
                uncertainty="missing",
            )
        target = (ability or "").strip().lower()
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for r in self.store.active_relations(subject_id=cur, type="CAN"):
                val = str(r.object_value).lower()
                if val == target or target in val.split():
                    src = next(
                        (c.labels[0] for c in self.store.all_concepts() if c.concept_id == cur),
                        cur,
                    )
                    note = "" if cur == found[0].concept_id else f" (inherited via IS_A from {src})"
                    return make_response(
                        f"Yes — recorded that {subject} can {ability}{note}.",
                        referenced_concepts=[found[0].concept_id],
                        evidence_ids=[evidence_id],
                    )
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        return make_response(
            f"No — I have no CAN '{ability}' for {subject} (including IS_A inheritance).",
            uncertainty="missing",
            referenced_concepts=[found[0].concept_id],
        )

    def _list_can(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(
                f"Unknown — teach me what {label} is.",
                uncertainty="missing",
            )
        abilities = []
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for r in self.store.active_relations(subject_id=cur, type="CAN"):
                abilities.append(str(r.object_value))
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        abilities = list(dict.fromkeys(abilities))
        if not abilities:
            return make_response(
                f"I have '{label}' but no CAN abilities yet.",
                uncertainty="missing",
                referenced_concepts=[found[0].concept_id],
            )
        return make_response(
            f"{label} can: {', '.join(abilities)}.",
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _query_before(self, earlier, later, evidence_id: str) -> GenesisResponse:
        fa = self.store.find_by_label(earlier or "")
        fb = self.store.find_by_label(later or "")
        if not fa or not fb:
            missing = earlier if not fa else later
            return make_response(
                f"I cannot order yet — missing acquired concept '{missing}'.",
                uncertainty="missing",
            )
        ok, seen = self._walk_concept_edges(fa[0].concept_id, fb[0].concept_id, "BEFORE")
        if ok:
            hops = max(0, len(seen) - 1)
            note = " (transitive)" if hops > 1 else ""
            return make_response(
                f"Yes — recorded that {earlier} is before {later}{note}.",
                referenced_concepts=[fa[0].concept_id, fb[0].concept_id],
                evidence_ids=[evidence_id],
            )
        return make_response(
            f"No — I cannot conclude {earlier} is before {later} from active BEFORE relations.",
            uncertainty="missing",
            referenced_concepts=[fa[0].concept_id, fb[0].concept_id],
        )

    def _query_name(self, kind, owner, evidence_id):
        matches = []
        premises = []
        for c in self.store.all_concepts():
            for r in self.store.active_relations(subject_id=c.concept_id, type="OWNED_BY"):
                if r.object_value == owner and f"kind={kind.lower()}" == r.context.lower():
                    matches.append(c)
                    premises.append(r)
        if not matches:
            return make_response(f"I do not have a recorded name for your {kind}.", uncertainty="missing")
        unique = {c.concept_id: c for c in matches}
        labels = [c.labels[0] for c in unique.values()]
        trace = self.reasoner._trace([[p] for p in premises], ["ownership_lookup"])
        return make_response(
            ", ".join(labels) + (". Which one do you mean?" if len(labels) > 1 else "."),
            referenced_concepts=list(unique),
            evidence_ids=trace["evidence_ids"], derivation={**trace, "question_event_id": evidence_id},
            uncertainty="multiple_named_entities" if len(labels) > 1 else "",
        )

    def _query_owner(self, name, evidence_id):
        found = self.store.find_by_label(name)
        if not found:
            return make_response(f"I do not have a concept labeled {name}.", uncertainty="missing")
        c = found[0]
        owns = self.store.active_relations(subject_id=c.concept_id, type="OWNED_BY", include_negated=True)
        if not owns:
            return make_response(f"I know {name}, but not who owns it.", uncertainty="missing")
        owners = {r.object_value for r in owns if not r.negated}
        denied = {r.object_value for r in owns if r.negated}
        trace = self.reasoner._trace([[r] for r in owns], ["ownership_lookup"])
        if not owners:
            return make_response(f"I have ownership denials for {name}, but no supported current owner.",
                                 uncertainty="unknown", evidence_ids=trace["evidence_ids"], derivation=trace)
        if len(owners) != 1 or owners & denied:
            return make_response(
                f"I have conflicting ownership claims for {name}: " + ", ".join(sorted(owners | denied)) + ". Which is current?",
                referenced_concepts=[c.concept_id], evidence_ids=trace["evidence_ids"],
                uncertainty="conflict", derivation={**trace, "status": "conflict"},
            )
        owner = next(iter(owners))
        kind = "thing"
        if "kind=" in owns[0].context:
            kind = owns[0].context.split("kind=", 1)[1].split()[0]
        text = f"Your {kind}." if owner == "user" else (
            f"Your friend's {kind}." if owner == "friend" else f"Owned by {owner}."
        )
        return make_response(text, referenced_concepts=[c.concept_id], evidence_ids=trace["evidence_ids"],
                             derivation={**trace, "status": "known", "question_event_id": evidence_id})

    def _query_causes(self, label, evidence_id, *, direction: str):
        found = self.store.find_by_label(label)
        if not found:
            return make_response(f"I do not know '{label}' yet.", uncertainty="missing")
        c = found[0]
        if direction == "forward":
            # BFS along CAUSES for direct + transitive effects
            queue = [c.concept_id]
            seen = {c.concept_id}
            outs: list[str] = []
            while queue:
                cur = queue.pop(0)
                for r in self.store.active_relations(subject_id=cur, type="CAUSES"):
                    if r.object_is_concept:
                        oc = self.store.get_concept(r.object_value)
                        name = oc.labels[0] if oc and oc.labels else r.object_value
                        if r.object_value not in seen:
                            seen.add(r.object_value)
                            outs.append(name)
                            queue.append(r.object_value)
                    else:
                        if r.object_value not in outs:
                            outs.append(r.object_value)
            if not outs:
                return make_response(f"I have no CAUSES relation recorded for {label}.", uncertainty="missing")
            return make_response(
                f"{label} causes {', '.join(outs)} (user-supplied; includes transitive).",
                referenced_concepts=list(seen),
                evidence_ids=[evidence_id],
            )
        # backward: what causes label
        hits = []
        for r in self.store.active_relations(type="CAUSES"):
            target = r.object_value
            if r.object_is_concept and target == c.concept_id:
                sub = next((x.labels[0] for x in self.store.all_concepts() if x.concept_id == r.subject_id), r.subject_id)
                hits.append(sub)
            elif (not r.object_is_concept) and target.lower() == label.lower():
                sub = next((x.labels[0] for x in self.store.all_concepts() if x.concept_id == r.subject_id), r.subject_id)
                hits.append(sub)
        if not hits:
            return make_response(f"I have no recorded cause for {label}.", uncertainty="missing")
        return make_response(
            f"{', '.join(hits)} cause(s) {label} (user-supplied).",
            referenced_concepts=[c.concept_id],
            evidence_ids=[evidence_id],
        )

    def _query_research(self, query, evidence_id, *, session_id="conversation"):
        if self.ops is None or not hasattr(self.ops, "research"):
            return make_response("The source-reading path is unavailable.", uncertainty="research_unavailable")
        query = str(query or "").strip()
        # Resolve curated topic → public URL so "look up epistemology" works.
        lookup = query
        if not query.startswith(("http://", "https://")):
            try:
                from .world_fabric import source_url_for, fabric_for
                url = source_url_for(query)
                if url:
                    lookup = url
                elif fabric_for(query):
                    # Local fabric available — close without network.
                    acquired = self._auto_close_gap(query, evidence_id=evidence_id, session_id=session_id)
                    if acquired:
                        return self._query_means(query, evidence_id)
            except Exception:
                pass
        result = self.ops.research(lookup, session_id=session_id,
                                   allow_network=lookup.startswith(("http://", "https://")))
        if result.get("status") == "ok" and isinstance(result.get("response"), dict):
            return GenesisResponse(**result["response"])
        reason = result.get("reason") or result.get("error") or result.get("status") or "unavailable"
        return make_response(
            f"I could not retrieve that source: {reason}. "
            "Give a public page URL to read; no general web-search provider is configured.",
            uncertainty="research_unavailable", evidence_ids=[evidence_id],
            derivation={"path": "source_reader", "status": result.get("status"), "reason": str(reason)},
        )

    def _query_used_for(self, label, evidence_id):
        found = self.store.find_by_label(label)
        if not found:
            return make_response(f"I do not know what a {label} is yet.", uncertainty="missing")
        # Direct use, else inherit along IS_A chain
        queue = [found[0].concept_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            uses = self.store.active_relations(subject_id=cur, type="USED_FOR")
            if uses:
                src = next(
                    (c.labels[0] for c in self.store.all_concepts() if c.concept_id == cur),
                    label,
                )
                note = "" if cur == found[0].concept_id else f" (inherited via IS_A from {src})"
                return make_response(
                    f"{uses[0].object_value}, according to what you taught me{note}.",
                    referenced_concepts=list(seen),
                    evidence_ids=[evidence_id],
                )
            for r in self.store.active_relations(subject_id=cur, type="IS_A"):
                if r.object_is_concept and r.object_value not in seen:
                    queue.append(r.object_value)
        return make_response(f"I have '{label}' but no recorded use.", uncertainty="missing")

    def _walk_concept_edges(self, start: str, goal: str, rel_type: str) -> tuple[bool, set[str]]:
        edges: dict[str, list[str]] = {}
        for r in self.store.active_relations(type=rel_type):
            if r.object_is_concept:
                edges.setdefault(r.subject_id, []).append(r.object_value)
        seen, queue, ok = {start}, [start], start == goal
        while queue and not ok:
            cur = queue.pop(0)
            for nxt in edges.get(cur) or []:
                if nxt in seen:
                    continue
                if nxt == goal:
                    return True, seen | {goal}
                seen.add(nxt)
                queue.append(nxt)
        return ok, seen

    def _query_located(self, inner, outer, evidence_id):
        fa, fb = self.store.find_by_label(inner), self.store.find_by_label(outer)
        if not fa or not fb:
            return make_response("I am missing one of those concepts.", uncertainty="missing")
        ok, seen = self._walk_concept_edges(fa[0].concept_id, fb[0].concept_id, "LOCATED_IN")
        if ok:
            return make_response(
                f"Yes — from stored containment, {inner} is inside {outer}.",
                referenced_concepts=list(seen | {fb[0].concept_id}),
                evidence_ids=[evidence_id],
            )
        return make_response(
            f"I cannot conclude {inner} is inside {outer} from active relations.",
            uncertainty="unsupported_inference",
        )

    def _query_isa(self, subject, obj, evidence_id):
        fa, fb = self.store.find_by_label(subject), self.store.find_by_label(obj)
        if not fa or not fb:
            return make_response(
                f"I am missing an acquired concept for '{subject if not fa else obj}'.",
                uncertainty="missing",
            )
        # Explicit DIFFERENT_FROM / "is not a" blocks false IS_A affirmation
        diffs = self.store.active_relations(type="DIFFERENT_FROM")
        sid, oid = fa[0].concept_id, fb[0].concept_id
        for r in diffs:
            pair = {r.subject_id, r.object_value if r.object_is_concept else None}
            if sid in pair and oid in pair:
                return make_response(
                    f"No — recorded that {subject} is not a {obj} (DIFFERENT_FROM).",
                    referenced_concepts=[sid, oid],
                    evidence_ids=[evidence_id],
                )
            if r.subject_id == sid and (
                (r.object_is_concept and r.object_value == oid)
                or ((not r.object_is_concept) and str(r.object_value).lower() == obj.lower())
            ):
                return make_response(
                    f"No — recorded that {subject} is not a {obj} (DIFFERENT_FROM).",
                    referenced_concepts=[sid, oid],
                    evidence_ids=[evidence_id],
                )
            if r.subject_id == oid and (
                (r.object_is_concept and r.object_value == sid)
                or ((not r.object_is_concept) and str(r.object_value).lower() == subject.lower())
            ):
                return make_response(
                    f"No — recorded that {subject} is not a {obj} (DIFFERENT_FROM).",
                    referenced_concepts=[sid, oid],
                    evidence_ids=[evidence_id],
                )
        ok, seen = self._walk_concept_edges(fa[0].concept_id, fb[0].concept_id, "IS_A")
        if ok:
            article = "an" if obj[:1].lower() in "aeiou" else "a"
            return make_response(
                f"Yes — from stored IS_A chain, {subject} is {article} {obj}.",
                referenced_concepts=list(seen | {fb[0].concept_id}),
                evidence_ids=[evidence_id],
            )
        return make_response(
            f"I cannot conclude {subject} is a {obj} from active IS_A relations.",
            uncertainty="unsupported_inference",
        )

    def _list_isa(self, kind, evidence_id):
        found = self.store.find_by_label(kind or "")
        if not found:
            return make_response(f"I do not know kind '{kind}' yet.", uncertainty="missing")
        goal = found[0].concept_id
        hits = []
        for c in self.store.all_concepts():
            if c.concept_id == goal:
                continue
            ok, _ = self._walk_concept_edges(c.concept_id, goal, "IS_A")
            if ok and c.labels:
                hits.append(c.labels[0])
        if not hits:
            return make_response(
                f"I have '{kind}' but no recorded subtypes via IS_A.",
                uncertainty="missing",
            )
        return make_response(
            f"Known kinds of {kind}: {', '.join(sorted(set(hits)))}.",
            referenced_concepts=[goal],
            evidence_ids=[evidence_id],
        )

    def _same_as_ids(self, concept_id: str) -> list[str]:
        ids = {concept_id}
        for r in self.store.active_relations(type="SAME_AS"):
            if not r.object_is_concept:
                continue
            if r.subject_id == concept_id:
                ids.add(r.object_value)
            if r.object_value == concept_id:
                ids.add(r.subject_id)
        return list(ids)

    def _auto_close_gap(self, label: str, *, evidence_id: str, session_id: str = "conversation") -> list[str]:
        """Engineer-close an unknown without waiting for the founder to teach."""
        from .events import make_event
        from .world_fabric import fabric_for, source_url_for

        lab = (label or "").strip()
        if not lab or lab.casefold() in {"thanks", "thank", "have", "the", "a", "an", "is", "of", "to", "and"}:
            return []
        acquired: list[str] = []
        triples = fabric_for(lab)
        for subj, rel, obj in triples[:12]:
            try:
                spoken = f"{subj} {rel.lower().replace('_', ' ')} {obj}"
                event = make_event(
                    modality="TEXT",
                    session_id=session_id,
                    source_id="world_fabric",
                    payload={"text": spoken},
                    provenance={"adapter": "world_fabric", "kind": "engineer_seed"},
                )
                op = SemanticOp("teach", rel, subj, obj, {"_session_id": session_id})
                self._teach(op, evidence_id, event)
                acquired.append(f"{subj}:{rel}")
            except Exception:
                continue
        if acquired:
            try:
                from .cognon_units import retire_hypothesis_cognons
                retire_hypothesis_cognons(self.mind, {lab, *(t.split(":")[0] for t in acquired)})
            except Exception:
                pass
            return acquired

        # No local fabric: read a curated public source and take a MEANS hold.
        url = source_url_for(lab)
        if not url or self.ops is None or not hasattr(self.ops, "research"):
            return []
        try:
            result = self.ops.research(url, session_id=session_id, allow_network=True)
        except Exception:
            return []
        if result.get("status") != "ok":
            return []
        text = ""
        if isinstance(result.get("record"), dict):
            text = str(result["record"].get("relevant_passage") or result["record"].get("extracted_text") or "")
        if not text and isinstance(result.get("response"), dict):
            text = str(result["response"].get("text") or "")
        sentence = ""
        for chunk in text.replace("\n", " ").split(". "):
            chunk = chunk.strip().strip(".")
            if len(chunk) >= 40:
                sentence = chunk[:280]
                break
        if not sentence:
            return []
        try:
            spoken = f"{lab} means {sentence}"
            event = make_event(
                modality="TEXT",
                session_id=session_id,
                source_id="research_broker",
                payload={"text": spoken},
                provenance={"adapter": "research_broker", "kind": "source_means", "url": url},
            )
            op = SemanticOp("teach", "MEANS", lab, sentence, {"_session_id": session_id})
            self._teach(op, evidence_id, event)
            try:
                from .cognon_units import retire_hypothesis_cognons
                retire_hypothesis_cognons(self.mind, {lab})
            except Exception:
                pass
            return [f"{lab}:MEANS:research"]
        except Exception:
            return []

    def _think(
        self,
        focus: str,
        terms: list[str],
        evidence_id: str,
        raw: str,
    ) -> GenesisResponse:
        """Light related structure. Weak light = unknown gap + pursuit to close it."""
        terms = [t for t in (terms or []) if t] or _focus_terms(focus or raw)
        if focus and focus.casefold() not in {t.casefold() for t in terms}:
            terms = [focus] + terms
        lit = self.activation.activate(raw or focus, terms)
        self.last_activation = lit.to_dict()
        refs = []
        for t in terms:
            found = self.store.find_by_label(t)
            if found:
                refs.append(found[0].concept_id)

        if lit.fired and not lit.unknown:
            lines = [e.line() for e in lit.fired[:8]]
            head = focus or (terms[0] if terms else "that")
            text = f"{head}: " + "; ".join(lines) + "."
            top = sorted(lit.activation.items(), key=lambda kv: -kv[1])[:6]
            if top:
                text += " Lit — " + ", ".join(n for n, _ in top) + "."
            return make_response(
                text,
                referenced_concepts=refs,
                evidence_ids=[evidence_id],
                derivation={"path": "activation", "activation": lit.to_dict()},
            )

        # Unknown / weak: engineer auto-close from world fabric / research, then re-fire.
        head = focus or (terms[0] if terms else raw)
        closed_now = self._auto_close_gap(head, evidence_id=evidence_id, session_id="conversation")
        if closed_now:
            # Re-activate with newly acquired structure.
            lit2 = self.activation.activate(raw or focus, terms)
            self.last_activation = lit2.to_dict()
            if lit2.fired and not lit2.unknown:
                lines = [e.line() for e in lit2.fired[:8]]
                text = f"{head}: " + "; ".join(lines) + "."
                top = sorted(lit2.activation.items(), key=lambda kv: -kv[1])[:6]
                if top:
                    text += " Lit — " + ", ".join(n for n, _ in top) + "."
                text += " Closed by acquiring fabric."
                return make_response(
                    text,
                    referenced_concepts=refs,
                    evidence_ids=[evidence_id],
                    derivation={"path": "activation_auto_close", "activation": lit2.to_dict(), "acquired": closed_now},
                )
        parts = []
        parts.append(f"Unknown fires on {head}.")
        if lit.fired:
            parts.append("Partial: " + "; ".join(e.line() for e in lit.fired[:5]) + ".")
        if lit.pursuit:
            parts.append("Closing: " + " · ".join(lit.pursuit[:3]) + ".")
        for t in terms:
            found = self.store.find_by_label(t)
            if not found:
                continue
            means = self.store.active_relations(subject_id=found[0].concept_id, type="MEANS")
            if means:
                parts.append(f"Try hold: {t} means {means[0].object_value}.")
                break
        return make_response(
            " ".join(parts),
            uncertainty="gap",
            referenced_concepts=refs,
            evidence_ids=[evidence_id],
            proposed_actions=[
                {"kind": "close_gap", "focus": head, "need": need}
                for need in ("kind", "means", "cause_or_use")
            ],
            derivation={"path": "activation_gap", "activation": lit.to_dict()},
        )

    def _query_means(self, label, evidence_id: str) -> GenesisResponse:
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(f"Unknown — teach me what {label} means.", uncertainty="missing")
        senses = []
        for r in self.store.active_relations(subject_id=found[0].concept_id, type="MEANS"):
            senses.append(str(r.object_value))
        if not senses:
            return make_response(
                f"I know {label}, but not what it means yet.",
                uncertainty="missing",
                referenced_concepts=[found[0].concept_id],
            )
        return make_response(
            f"{label} means {senses[0]}."
            + (f" Also: {'; '.join(senses[1:3])}." if len(senses) > 1 else ""),
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _describe_user(self, evidence_id: str) -> GenesisResponse:
        """Answer who the human partner is from taught identity facts."""
        bits: list[str] = []
        refs: list[str] = []
        for label in ("you", "user", "ezana"):
            found = self.store.find_by_label(label)
            if not found:
                continue
            described = self._describe(label, evidence_id)
            if described.uncertainty in {"missing", "missing_description"}:
                continue
            text = described.text
            if label == "you":
                # "you a founder; is/has ezana" → "You are a founder…"
                # Never rewrite ordinary properties (alive, etc.) into "named".
                body = text
                if body.lower().startswith("you "):
                    body = body[4:]
                body = re.sub(r"\bis/has\s+", "", body, count=1)
                body = re.sub(r"\bnamed\s+alive\b", "alive", body, flags=re.I)
                bits.append("You are " + body.lstrip())
            elif label == "user":
                body = text[5:] if text.lower().startswith("user ") else text
                bits.append("You are " + body.lstrip())
            else:
                bits.append(f"You are {label}" + (f" — {text[len(label):].lstrip(' ;.')}" if text.lower().startswith(label) else f". {text}"))
            refs.extend(described.referenced_concepts or [])
            if bits:
                break
        if bits:
            return make_response(
                bits[0],
                referenced_concepts=list(dict.fromkeys(refs)),
                evidence_ids=[evidence_id],
            )
        # Fall back to role facts only if no named identity yet.
        for label in ("founder", "human"):
            found = self.store.find_by_label(label)
            if not found:
                continue
            described = self._describe(label, evidence_id)
            if described.uncertainty in {"missing", "missing_description"}:
                continue
            return make_response(
                f"You are a {label}.",
                referenced_concepts=described.referenced_concepts,
                evidence_ids=[evidence_id],
            )
        return make_response(
            "Unknown — teach me who you are.",
            uncertainty="missing",
            evidence_ids=[evidence_id],
        )

    def _describe(self, label, evidence_id):
        found = self.store.find_by_label(label)
        if len(found) != 1:
            return make_response(f"Unknown — teach me what {label} is.", uncertainty="missing")
        c = found[0]
        phrases = {
            "IS_A": "is a",
            "HAS_PROPERTY": "is/has",
            "USED_FOR": "is used for",
            "CAN": "can",
            "LOCATED_IN": "is in",
            "OWNED_BY": "belongs to",
            "PART_OF": "is part of",
            "REQUIRES": "requires",
            "ENABLES": "enables",
            "CAUSES": "causes",
            "SAME_AS": "is the same as",
            "MEANS": "means",
        }
        bits, proofs, conflicts = [], [], []
        for relation in (
            "IS_A", "MEANS", "HAS_PROPERTY", "USED_FOR", "CAN", "LOCATED_IN",
            "OWNED_BY", "PART_OF", "REQUIRES", "ENABLES", "CAUSES", "SAME_AS",
        ):
            answer = self.reasoner.values(label, relation)
            phrase = phrases.get(relation, relation.lower().replace("_", " "))
            if answer.get("values"):
                vals = answer["values"][:8]
                if relation == "IS_A":
                    # Pronouns already name the subject; skip redundant "is a".
                    if str(label).casefold() in {"you", "i", "we", "they"}:
                        bits.extend(
                            f"{'an' if v[:1].lower() in 'aeiou' else 'a'} {v}" for v in vals
                        )
                    else:
                        bits.extend(
                            f"is {'an' if v[:1].lower() in 'aeiou' else 'a'} {v}" for v in vals
                        )
                elif relation == "MEANS":
                    bits.append(f"means {vals[0]}")
                else:
                    bits.append(f"{phrase} {', '.join(vals)}")
            if answer.get("denied"):
                bits.append(f"is not {phrase} {', '.join(answer['denied'][:8])}")
            if answer.get("conflicts"):
                conflicts.extend(f"{phrase}: {v}" for v in answer["conflicts"])
            if answer["derivation"]["premises"]:
                proofs.append(answer["derivation"])
        if not bits:
            if conflicts:
                return make_response(f"The descriptions of {label} conflict: " + "; ".join(conflicts),
                                     uncertainty="conflict", derivation={"proofs": proofs})
            return make_response(
                f"I know the word '{label}', but nothing about it yet.",
                referenced_concepts=[c.concept_id], uncertainty="missing_description",
            )
        evidence = sorted({e for p in proofs for e in p.get("evidence_ids", [])})
        return make_response(
            f"{label} " + "; ".join(bits[:10]) + "."
            + (" Conflicting claims: " + "; ".join(conflicts) + "." if conflicts else ""),
            referenced_concepts=[c.concept_id], evidence_ids=evidence,
            uncertainty="conflict" if conflicts else "",
            derivation={"path": "acquired_relational_description", "proofs": proofs,
                        "question_event_id": evidence_id, "epistemic_status": "conditional_on_recorded_claims"},
        )

    def _query_same_as(self, a, b, evidence_id):
        fa, fb = self.store.find_by_label(a or ""), self.store.find_by_label(b or "")
        if not fa or not fb:
            return make_response("I am missing one of those concepts.", uncertainty="missing")
        # direct SAME_AS either direction, or identical concept ids
        if fa[0].concept_id == fb[0].concept_id:
            return make_response(f"Yes — {a} and {b} label the same concept.")
        for r in self.store.active_relations(type="SAME_AS"):
            ends = {r.subject_id, r.object_value if r.object_is_concept else None}
            if fa[0].concept_id in ends and fb[0].concept_id in ends:
                return make_response(
                    f"Yes — recorded SAME_AS between {a} and {b}.",
                    referenced_concepts=[fa[0].concept_id, fb[0].concept_id],
                    evidence_ids=[evidence_id],
                )
        diffs = self.store.active_relations(type="DIFFERENT_FROM")
        for r in diffs:
            ends = {r.subject_id, r.object_value if r.object_is_concept else None}
            if fa[0].concept_id in ends and fb[0].concept_id in ends:
                return make_response(
                    f"No — recorded DIFFERENT_FROM between {a} and {b}.",
                    referenced_concepts=[fa[0].concept_id, fb[0].concept_id],
                    evidence_ids=[evidence_id],
                )
        return make_response(
            f"I cannot conclude SAME_AS for {a} and {b} from active relations.",
            uncertainty="unsupported_inference",
        )

    def _query_part_of(self, label, evidence_id):
        found = self.store.find_by_label(label or "")
        if not found:
            return make_response(f"I do not know '{label}' yet.", uncertainty="missing")
        rels = self.store.active_relations(subject_id=found[0].concept_id, type="PART_OF")
        if not rels:
            return make_response(f"I have no PART_OF relation for {label}.", uncertainty="missing")
        wholes = []
        for r in rels:
            if r.object_is_concept:
                oc = self.store.get_concept(r.object_value)
                wholes.append(oc.labels[0] if oc and oc.labels else r.object_value)
            else:
                wholes.append(r.object_value)
        return make_response(
            f"{label} is part of {', '.join(wholes)} (user-supplied).",
            referenced_concepts=[found[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _query_has_part(self, part_label, evidence_id):
        found = self.store.find_by_label(part_label or "")
        if not found:
            return make_response(f"I do not know '{part_label}' yet.", uncertainty="missing")
        part_id = found[0].concept_id
        wholes = []
        for r in self.store.active_relations(type="PART_OF"):
            # subject PART_OF object — subject is the part
            if r.subject_id != part_id:
                continue
            if r.object_is_concept:
                oc = self.store.get_concept(r.object_value)
                wholes.append(oc.labels[0] if oc and oc.labels else r.object_value)
            else:
                wholes.append(r.object_value)
        if not wholes:
            return make_response(
                f"I have no wholes recorded that include {part_label} as a part.",
                uncertainty="missing",
            )
        return make_response(
            f"Things that have {part_label} as a part: {', '.join(wholes)}.",
            evidence_ids=[evidence_id],
        )

    def _query_parts_of(self, whole_label, evidence_id):
        found = self.store.find_by_label(whole_label or "")
        if not found:
            return make_response(f"I do not know '{whole_label}' yet.", uncertainty="missing")
        whole_id = found[0].concept_id
        parts = []
        for r in self.store.active_relations(type="PART_OF"):
            target = r.object_value if r.object_is_concept else None
            if target == whole_id:
                sub = next(
                    (c.labels[0] for c in self.store.all_concepts() if c.concept_id == r.subject_id),
                    r.subject_id,
                )
                parts.append(sub)
        if not parts:
            return make_response(f"I have no parts recorded for {whole_label}.", uncertainty="missing")
        return make_response(
            f"Parts of {whole_label}: {', '.join(parts)}.",
            referenced_concepts=[whole_id],
            evidence_ids=[evidence_id],
        )

    def _compare(self, a, b, evidence_id):
        fa, fb = self.store.find_by_label(a or ""), self.store.find_by_label(b or "")
        if not fa or not fb:
            missing = a if not fa else b
            return make_response(
                f"I cannot compare yet — missing acquired concept '{missing}'.",
                uncertainty="missing",
            )
        def facts(c):
            out = []
            for r in self.store.active_relations(subject_id=c.concept_id)[:6]:
                obj = r.object_value
                if r.object_is_concept:
                    oc = self.store.get_concept(obj)
                    obj = oc.labels[0] if oc and oc.labels else obj
                out.append((r.type, obj))
            return out
        fa_facts, fb_facts = facts(fa[0]), facts(fb[0])
        shared = sorted(set(fa_facts) & set(fb_facts))
        only_a = sorted(set(fa_facts) - set(fb_facts))
        only_b = sorted(set(fb_facts) - set(fa_facts))
        return make_response(
            f"Compare {a} vs {b}: "
            f"shared={shared or 'none'}; "
            f"only {a}={only_a or 'none'}; "
            f"only {b}={only_b or 'none'}.",
            referenced_concepts=[fa[0].concept_id, fb[0].concept_id],
            evidence_ids=[evidence_id],
        )

    def _handle_vision(self, event: GenesisEvent) -> GenesisResponse:
        kind = event.payload.get("kind")
        if kind == "gesture_episode" and event.payload.get("label"):
            phase = event.payload.get("phase") or "START"
            if phase == "TEACH":
                return make_response(
                    f"Learned gesture evidence for '{event.payload['label']}' "
                    "(DTW exemplar bound to concept memory).",
                    evidence_ids=[event.event_id],
                )
            return make_response(
                f"I registered a gesture episode labeled '{event.payload['label']}' ({phase}).",
                evidence_ids=[event.event_id],
            )
        if kind == "object_episode":
            phase = event.payload.get("phase") or "RECOGNIZE"
            label = event.payload.get("label")
            if phase == "TEACH" and label:
                return make_response(
                    f"Learned object signature for '{label}' from the frame "
                    "(bound to concept memory).",
                    evidence_ids=[event.event_id],
                )
            if label:
                return make_response(
                    f"Recognized object '{label}' in the frame.",
                    evidence_ids=[event.event_id],
                )
            return make_response(
                "Frame received; no taught object signature matched.",
                uncertainty="unrecognized_object",
                evidence_ids=[event.event_id],
            )
        if kind == "hand_frame":
            rec = event.payload.get("recognition") or {}
            if rec.get("status") == "recognized" and rec.get("label"):
                return make_response(
                    f"Recognized gesture '{rec['label']}' (distance={rec.get('distance')}).",
                    evidence_ids=[event.event_id],
                )
            return make_response(
                f"Hand landmarks received (status={rec.get('status') or 'frame_only'}).",
                uncertainty="frame_only",
            )
        return make_response("Vision event received.", evidence_ids=[event.event_id])
