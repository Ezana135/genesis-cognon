"""Persistent acquired programs, structural reuse, and prospective predictions.

Numeric grammar and algebraic solvers are supplied infrastructure. Stored
programs are empirical hypotheses within that grammar, with explicit evidence,
context, alternatives and immutable prediction records.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Sequence
import copy
import hashlib
import json
import sqlite3
import time
import uuid

from .abstract_lib import expand_library_calls, extract_abstractions, stable_entry_id
from .cognon import ast_to_string, canonicalize_ast, eval_ast
from .experience import Experience, PredictionRecord
from .expr_search import LibraryEntry, description_cost, discover, numeric, normalize_numeric_ast
from .unit import GeneralCognon
from .typesystem import UNKNOWN, Unknown


@dataclass
class MindSnapshot:
    cognons: list[dict]
    library: list[dict]
    experiences: int
    abstractions: int
    predictions_pending: int


def _json_default(value):
    if isinstance(value, Fraction): return {"__fraction__": str(value)}
    if isinstance(value, Unknown): return {"__unknown__": True}
    raise TypeError(f"not serializable: {type(value).__name__}")


def _json_hook(value):
    if set(value) == {"__fraction__"}: return Fraction(value["__fraction__"])
    if value == {"__unknown__": True}: return UNKNOWN
    return value


def _dump(value):
    return json.dumps(value, default=_json_default, sort_keys=True, separators=(",", ":"))


def _load(value):
    return json.loads(value, object_hook=_json_hook)


def _uses(ast):
    found = set()
    def walk(node):
        if node.get("op") == "APPLY": found.add(node.get("fn"))
        for child in node.get("args", []): walk(child)
    walk(ast)
    return sorted(x for x in found if x)


class Mind:
    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self.cognons: dict[str, GeneralCognon] = {}
        self.library: dict[str, LibraryEntry] = {}
        self.experiences: list[Experience] = []
        self.predictions: dict[str, PredictionRecord] = {}
        self.events: list[dict[str, Any]] = []
        self._type_index: dict[str, list[str]] = {}
        self._library_aliases: dict[str, str] = {}
        self._library_signatures: dict[str, str] = {}
        self.conn = conn
        if conn is not None:
            self._init_db(conn)
            self._restore(conn)

    def _init_db(self, conn):
        # Individual statements preserve the caller's surrounding transaction.
        for sql in (
            "CREATE TABLE IF NOT EXISTS mind_cognons(id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS mind_cognon_versions(id TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(id,version))",
            "CREATE TABLE IF NOT EXISTS mind_library(id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS mind_experiences(id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS mind_events(rowid INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS mind_predictions(id TEXT PRIMARY KEY, payload TEXT NOT NULL, observed INTEGER NOT NULL DEFAULT 0)",
        ):
            conn.execute(sql)

    @contextmanager
    def _transaction(self):
        if self.conn is None:
            yield
            return
        name = "mind_" + uuid.uuid4().hex
        self.conn.execute(f"SAVEPOINT {name}")
        try:
            yield
            self.conn.execute(f"RELEASE SAVEPOINT {name}")
        except BaseException:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
            self.conn.execute(f"RELEASE SAVEPOINT {name}")
            raise

    def _restore(self, conn):
        for (payload,) in conn.execute("SELECT payload FROM mind_cognons ORDER BY rowid"):
            c = GeneralCognon.from_dict(_load(payload))
            self.cognons[c.id] = c
            self._index(c)
        for (payload,) in conn.execute("SELECT payload FROM mind_library ORDER BY id"):
            d = _load(payload)
            entry = LibraryEntry(**{k: v for k, v in d.items() if k in LibraryEntry.__dataclass_fields__})
            sig = stable_entry_id(entry.ast, entry.params)
            if sig in self._library_signatures:
                self._library_aliases[entry.id] = self._library_signatures[sig]
            else:
                self.library[entry.id] = entry
                self._library_signatures[sig] = entry.id
            self._library_aliases[sig] = self._library_signatures[sig]
        for (payload,) in conn.execute("SELECT payload FROM mind_experiences ORDER BY rowid"):
            self.experiences.append(Experience.from_dict(_load(payload)))
        for (payload,) in conn.execute("SELECT payload FROM mind_predictions ORDER BY rowid"):
            rec = PredictionRecord(**_load(payload))
            self.predictions[rec.prediction_id] = rec
        self.events = [_load(row[0]) for row in conn.execute(
            "SELECT payload FROM (SELECT rowid,payload FROM mind_events ORDER BY rowid DESC LIMIT 200) ORDER BY rowid")]

    def _index(self, c):
        for port in c.typed_outputs:
            ids = self._type_index.setdefault(port.type, [])
            if c.id not in ids: ids.append(c.id)

    def _persist_cognon(self, c):
        if self.conn is not None:
            old = self.conn.execute("SELECT payload FROM mind_cognons WHERE id=?", (c.id,)).fetchone()
            if old is not None:
                previous = _load(old[0])
                self.conn.execute("INSERT OR IGNORE INTO mind_cognon_versions(id,version,payload) VALUES(?,?,?)",
                                  (c.id,int(previous["version"]),old[0]))
                if old[0] != _dump(c.to_dict()) and c.version <= int(previous["version"]):
                    c.version = int(previous["version"])+1
            payload = _dump(c.to_dict())
            self.conn.execute("INSERT OR IGNORE INTO mind_cognon_versions(id,version,payload) VALUES(?,?,?)", (c.id,c.version,payload))
            self.conn.execute("INSERT OR REPLACE INTO mind_cognons(id,payload) VALUES(?,?)", (c.id,payload))

    def _persist_library(self, entry):
        if self.conn is not None:
            self.conn.execute("INSERT OR REPLACE INTO mind_library(id,payload) VALUES(?,?)", (entry.id, _dump(entry.__dict__)))

    def _persist_experience(self, experience):
        if self.conn is not None:
            self.conn.execute("INSERT OR IGNORE INTO mind_experiences(id,payload) VALUES(?,?)", (experience.experience_id, _dump(experience.to_dict())))

    def log_event(self, payload):
        if self.conn is not None:
            self.conn.execute("INSERT INTO mind_events(payload) VALUES(?)", (_dump(payload),))
        self.events.append(payload)
        if len(self.events) > 200: del self.events[:-200]

    def add_experience(self, experience):
        if any(e.experience_id == experience.experience_id for e in self.experiences): return
        self._persist_experience(experience)
        self.experiences.append(experience)

    def library_environment(self) -> dict:
        env = {e.id: {"ast": e.ast, "params": e.params} for e in self.library.values()}
        for alias, target in self._library_aliases.items():
            if target in env: env[alias] = env[target]
        for c in self.cognons.values():
            if c.status == "active":
                env[c.id] = {"ast": c.expression, "params": [p.name for p in c.typed_inputs]}
        return env

    def discovery_library(self) -> list[LibraryEntry]:
        environment = self.library_environment()
        entries = []
        for entry in self.library.values():
            try: body = expand_library_calls(entry.ast, environment)
            except ValueError: continue
            entries.append(replace(entry, ast=body))
        for c in self.cognons.values():
            if c.status != "active" or not c.typed_inputs: continue
            try: body = expand_library_calls(c.expression, environment)
            except ValueError: continue
            entries.append(LibraryEntry(c.id, [p.name for p in c.typed_inputs], body,
                len(c.typed_inputs), description_cost(c.expression),
                int(c.usage_statistics.get("success", 0)), int(c.usage_statistics.get("fail", 0)),
                origin="learned_program", source_ids=[c.id],
                param_types=[p.type for p in c.typed_inputs],
                output_type=c.typed_outputs[0].type if c.typed_outputs else "any"))
        return entries

    def _program_key(self, c):
        try:
            body = expand_library_calls(c.expression, self.library_environment())
        except ValueError:
            body = canonicalize_ast(c.expression)
        return _dump({"body": normalize_numeric_ast(body), "inputs": [(p.name,p.type) for p in c.typed_inputs],
            "outputs": [(p.name,p.type) for p in c.typed_outputs],
            "context": c.context_condition,
            "domain": c.applicability.get("domain_id", ""),
            "semantic_roles": c.applicability.get("semantic_roles", {}),
            "units": c.applicability.get("units", {})})

    def register_cognon(self, c: GeneralCognon, *, consolidate: bool = True) -> GeneralCognon:
        """Share an equivalent executable within its typed/domain context."""
        key = self._program_key(c)
        retained = next((g for g in self.cognons.values()
                         if g.status == "active" and self._program_key(g) == key), None)
        if retained is not None:
            evidence = list(dict.fromkeys(retained.supporting_evidence + c.supporting_evidence))
            changed = evidence != retained.supporting_evidence
            retained.supporting_evidence = evidence
            examples = list({
                _dump(ex): ex for ex in (
                    retained.applicability.get("training_examples", [])
                    + c.applicability.get("training_examples", []))
            }.values())
            if examples:
                alternatives = []
                environment = self.library_environment()
                candidates = c.applicability.get("alternatives", [c.expression])
                for ast in candidates:
                    try:
                        fits = all(numeric(eval_ast(ast, {**environment, **ex["input"]}, budget=[4096]))
                                   == numeric(ex["output"]) for ex in examples)
                    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError, RuntimeError):
                        fits = False
                    if fits and ast not in alternatives: alternatives.append(ast)
                changed = changed or examples != retained.applicability.get("training_examples")
                changed = changed or retained.applicability.get("alternatives") != (alternatives or [retained.expression])
                retained.applicability["training_examples"] = examples[-512:]
                retained.applicability["alternatives"] = alternatives or [retained.expression]
            if changed: retained.version += 1
            self._persist_cognon(retained)
            self.log_event({"kind": "cognon_evidence_extended", "cognon_id": retained.id,
                            "new_evidence": c.supporting_evidence, "created_new_unit": False})
            return retained
        if c.id in self.cognons:
            raise ValueError("existing Cognon identity cannot replace a different program")
        self.cognons[c.id] = c
        self._index(c)
        self._persist_cognon(c)
        if consolidate: self.consolidate()
        return c

    def consolidate(self, *, max_seconds: float = 0.2):
        env = self.library_environment()
        bodies = []
        sources = {}
        for c in list(self.cognons.values())[-128:]:
            if c.status != "active": continue
            try: body = expand_library_calls(c.expression, env)
            except ValueError: continue
            bodies.append(body)
            sources.setdefault(_dump(body), []).append(c.id)
        accepted = []
        for proposal in extract_abstractions(bodies, max_seconds=max_seconds):
            entry = proposal.entry
            sig = stable_entry_id(entry.ast, entry.params)
            if sig in self._library_signatures: continue
            entry.source_ids = sorted({cid for ast in proposal.supporting_asts for cid in sources.get(_dump(ast), [])})
            self.library[entry.id] = entry
            self._library_signatures[sig] = entry.id
            self._persist_library(entry)
            self.log_event({"kind": "abstraction_accepted", "id": entry.id,
                "benefit": proposal.benefit, "original_cost": proposal.original_cost,
                "shared_cost": proposal.shared_cost, "source_ids": entry.source_ids,
                "expression": ast_to_string(entry.ast), "verification": "exact_structural_reconstruction"})
            accepted.append(entry.id)
        return accepted

    def learn_from_pairs(self, observations, var_names, *, allow_library=True,
                         evidence_tag="", max_seconds=10.0, allow_closed_form=True,
                         domain_id="", context=None, max_candidates=10_000, max_depth=5):
        started = time.perf_counter()
        result = discover(observations, var_names, self.discovery_library(),
            allow_library=allow_library, max_seconds=max_seconds,
            allow_closed_form=allow_closed_form, max_candidates=max_candidates, max_depth=max_depth)
        best = result.get("best")
        if not best:
            self.log_event({"kind": "discovery_failed", "meta": result.get("meta"),
                            "candidates": result.get("candidates_evaluated")})
            return result
        from .unit import make_cognon
        origin = "reused_abstraction" if best.get("uses_library") else "learned_empirical"
        evidence_id = evidence_tag or "batch_" + hashlib.sha256(_dump(list(observations)).encode()).hexdigest()[:16]
        c = make_cognon(expression=best["ast"], inputs=[(v,"rational") for v in var_names],
            outputs=[("y","rational")], origin=origin, evidence=[evidence_id],
            dependencies=_uses(best["ast"]), cost=float(best.get("score") or 1.0))
        c.context_condition = dict(context or {})
        c.applicability.update(domain_id=domain_id,
            search_scope=(result.get("meta") or {}).get("scope", "bounded_numeric_grammar"),
            training_examples=[{"input": env, "output": y} for env,y in observations],
            alternatives=[f["ast"] for f in result.get("fits", [])[:12]])
        c.uncertainty_model = "conditional_on_affine_family" if (result.get("meta") or {}).get("path") == "affine_closed_form" else "candidate_set"
        previous_ids = set(self.cognons)
        with self._transaction():
            retained = self.register_cognon(c, consolidate=False)
            # Unseen evidence does not manufacture a new executable object.
            for lid in best.get("uses_library", []):
                canonical = self._library_aliases.get(lid, lid)
                if canonical in self.library:
                    self.library[canonical].success += 1
                    self._persist_library(self.library[canonical])
            remaining = float(max_seconds) - (time.perf_counter()-started)
            if remaining > 0 and retained.id not in previous_ids:
                self.consolidate(max_seconds=min(0.2, remaining))
            result.update(cognon_id=retained.id, origin=origin,
                          created_new_unit=retained.id not in previous_ids)
            self.log_event({"kind": "cognon_learned", "cognon_id": retained.id,
                "expression": best["expression"], "uses_library": best.get("uses_library", []),
                "score": best.get("score"), "evidence_id": evidence_id,
                "created_new_unit": result["created_new_unit"]})
        result.setdefault("meta", {})["total_elapsed"] = time.perf_counter()-started
        return result

    def prediction_details(self, cognon_id: str, env: dict[str, Any]) -> dict:
        c = self.cognons[cognon_id]
        trace = {"cognon_id": c.id, "version": c.version, "evidence_ids": list(c.supporting_evidence),
                 "dependencies": list(c.dependencies), "bindings": dict(env),
                 "scope": c.uncertainty_model}
        if c.status != "active":
            return {"status": "unknown", "value": UNKNOWN, "alternatives": [], "trace": trace,
                    "reason": "inactive_or_contradicted_program"}
        library = self.library_environment()
        result = c.evaluate(env, library=library)
        value = result.get("y", next(iter(result.values())) if result else UNKNOWN)
        if isinstance(value, Unknown):
            return {"status": "unknown", "value": UNKNOWN, "alternatives": [], "trace": trace}
        alternatives = []
        for ast in c.applicability.get("alternatives", [c.expression]):
            try:
                out = eval_ast(ast, {**library, **env}, budget=[4096])
                if all(numeric(out) != numeric(v) for v in alternatives): alternatives.append(out)
            except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError, RuntimeError):
                continue
        if len(alternatives) > 1:
            return {"status": "ambiguous", "value": UNKNOWN, "alternatives": alternatives, "trace": trace}
        return {"status": "ok", "value": value, "alternatives": alternatives, "trace": trace}

    def predict_value(self, cognon_id, env):
        # Queries are read-only: asking repeatedly does not count as learning.
        return self.prediction_details(cognon_id, env)["value"]

    def persist_prediction(self, record: PredictionRecord) -> None:
        """Persist an immutable committed prediction; outcomes use their own CAS."""
        payload = _dump(record.to_dict())
        if record.outcome_ms is not None or record.outcome is not None or record.residual is not None:
            raise ValueError("new prediction must be committed before its outcome")
        if self.conn is not None:
            with self._transaction():
                old = self.conn.execute("SELECT payload FROM mind_predictions WHERE id=?", (record.prediction_id,)).fetchone()
                if old is not None and old[0] != payload:
                    raise ValueError("committed prediction is immutable")
                self.conn.execute("INSERT OR IGNORE INTO mind_predictions(id,payload,observed) VALUES(?,?,0)", (record.prediction_id,payload))
        elif record.prediction_id in self.predictions and _dump(self.predictions[record.prediction_id].to_dict()) != payload:
            raise ValueError("committed prediction is immutable")
        self.predictions[record.prediction_id] = copy.deepcopy(record)

    def commit_prediction(self, cognon_id, env):
        c = self.cognons[cognon_id]
        prediction = self.predict_value(cognon_id, env)
        record = PredictionRecord(str(uuid.uuid4()), [cognon_id], copy.deepcopy(c.expression),
            prediction, f"{cognon_id}:v{c.version}", int(time.time()*1000))
        self.persist_prediction(record)
        return copy.deepcopy(self.predictions[record.prediction_id])

    def observe_outcome(self, prediction_id, outcome):
        if prediction_id not in self.predictions:
            raise ValueError(f"unknown prediction_id {prediction_id}")
        record = self.predictions[prediction_id]
        if record.outcome_ms is not None:
            raise ValueError(f"double reveal rejected for prediction_id {prediction_id}")
        if isinstance(record.predicted, Unknown):
            residual = None
        else:
            try:
                difference = abs(numeric(record.predicted)-numeric(outcome))
                # Exact comparison drives invalidation. Float telemetry must not
                # round a tiny but real contradiction down to a successful zero.
                if not difference:
                    residual = 0.0
                else:
                    try: residual = min(float(difference), 1e308)
                    except OverflowError: residual = 1e308
                    residual = max(residual, 5e-324)
            except (ValueError, TypeError, OverflowError):
                residual = 0.0 if record.predicted == outcome else 1.0
        updated = replace(record, outcome=outcome, outcome_ms=int(time.time()*1000), residual=residual)
        original_c = self.cognons.get(record.cognon_ids[0]) if record.cognon_ids else None
        c = copy.deepcopy(original_c) if original_c is not None else None
        current_program = c is not None and canonicalize_ast(c.expression) == canonicalize_ast(record.expression or {})
        status = c.status if c is not None else "no_cognon"
        if current_program and residual is not None:
            if residual == 0:
                c.usage_statistics["success"] = int(c.usage_statistics.get("success",0))+1
                if prediction_id not in c.supporting_evidence: c.supporting_evidence.append(prediction_id)
            else:
                c.usage_statistics["fail"] = int(c.usage_statistics.get("fail",0))+1
                c.contradicting_evidence.append(prediction_id)
                # Exact fitted programs lose active status on one actual contradiction.
                c.status = "hypothesis"
            c.version += 1
            status = c.status
        event = {"kind": "outcome_observed", "prediction_id": prediction_id,
                 "residual": residual, "status": status, "model_version": record.model_version}
        with self._transaction():
            if self.conn is not None:
                changed = self.conn.execute("UPDATE mind_predictions SET payload=?,observed=1 WHERE id=? AND observed=0", (_dump(updated.to_dict()),prediction_id)).rowcount
                if changed != 1: raise ValueError(f"double reveal rejected for prediction_id {prediction_id}")
                if current_program: self._persist_cognon(c)
                self.conn.execute("INSERT INTO mind_events(payload) VALUES(?)", (_dump(event),))
        self.predictions[prediction_id] = updated
        if current_program: self.cognons[c.id] = c
        self.events.append(event)
        if len(self.events)>200: del self.events[:-200]
        return {"prediction_id":prediction_id,"residual":residual,"status":status}

    def speculative(self, cognon_id, env):
        value = self.predict_value(cognon_id, env)
        return {"kind":"hypothetical","cognon_id":cognon_id,"env":env,
                "predicted":str(value),"committed_as_observation":False}

    def invert(self, cognon_id, known_output, known_inputs):
        c = self.cognons[cognon_id]
        missing = [p.name for p in c.typed_inputs if p.name not in known_inputs]
        if len(missing)!=1: return {"status":"unsupported","reason":"exactly one unknown input required"}
        var, solutions = missing[0], []
        for candidate in sorted(set([Fraction(i) for i in range(-20,41)]+[Fraction(i,2) for i in range(-10,11)])):
            try:
                if numeric(self.predict_value(cognon_id,{**known_inputs,var:candidate})) == numeric(known_output):
                    solutions.append(candidate)
            except (ValueError,TypeError,OverflowError): continue
        if not solutions: return {"status":"no_solution_in_search_domain","variable":var,"exhaustive":False}
        # A finite grid cannot prove a unique solution over the rationals.
        return {"status":"candidate" if len(solutions)==1 else "multiple",
                "variable":var,"value":str(solutions[0]) if len(solutions)==1 else None,
                "values":[str(s) for s in solutions[:8]],"exhaustive":False}

    def state_digest(self):
        cognons = []
        for c in self.cognons.values():
            d = c.to_dict()
            d.pop("created_ms",None)
            cognons.append(d)
        payload = {"cognons":sorted(cognons,key=lambda c:c["id"]),
                   "library":[e.__dict__ for e in sorted(self.library.values(),key=lambda e:e.id)]}
        return hashlib.sha256(_dump(payload).encode()).hexdigest()

    def snapshot(self):
        return {"cognons":[c.to_dict() for c in self.cognons.values()],
            "library":[{"id":e.id,"params":e.params,"expression":ast_to_string(e.ast),
                        "arity":e.arity,"success":e.success,"fail":e.fail,"source_ids":e.source_ids,
                        "origin":e.origin} for e in self.library.values()],
            "experiences":len(self.experiences),"abstractions":len(self.library),
            "legacy_library_aliases":len(self._library_aliases),"events":self.events[-40:],
            "predictions_pending":sum(p.outcome_ms is None for p in self.predictions.values())}
