#!/usr/bin/env python3
"""Genesis V2 / Cognon V1 — conversational application (Mission 3). Loopback :8766."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from datetime import datetime, timezone
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote, parse_qs

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.core.cognon import ast_to_string  # noqa: E402
from cognon_v1.core.runtime import CognonRuntime  # noqa: E402
from cognon_v1.core.events import make_event, make_response  # noqa: E402
from cognon_v1.evaluation.experiments import run_all  # noqa: E402
from cognon_v1.language.interface import LanguageInterface  # noqa: E402


DEFAULT_DB = ROOT / "data" / "cognon_v1.sqlite"
STATIC = ROOT / "static"
MAX_REQUEST_BYTES = 8 * 1024 * 1024


class AppState:
    def __init__(self, db_path: Path) -> None:
        self.runtime = CognonRuntime(db_path)
        self.language = LanguageInterface(self.runtime)
        self.lock = threading.RLock()
        self.experiment_thread: threading.Thread | None = None
        self.experiment_log: list[dict] = []
        self.session_id = "session_" + str(uuid.uuid4())[:8]


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("cognon_v1: " + (fmt % args) + "\n")

        def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, default=str, allow_nan=False).encode("utf-8"))

        def _local_request(self) -> bool:
            # Loopback binding alone does not prevent a hostile website posting
            # to localhost. Keep the private memory API same-origin.
            host = urlparse("http://" + (self.headers.get("Host") or ""))
            try:
                valid = host.hostname in {"127.0.0.1", "localhost", "::1"} and host.port == self.server.server_port
                origin = self.headers.get("Origin")
                if origin:
                    parsed = urlparse(origin)
                    valid = valid and parsed.scheme == "http" and parsed.netloc == host.netloc
                valid = valid and self.headers.get("Sec-Fetch-Site", "none") != "cross-site"
            except ValueError:
                valid = False
            if not valid:
                self._json(403, {"error": "This local application accepts same-origin requests only."})
            return valid

        def _read_json(self):
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("streaming request bodies are not supported")
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("request body exceeds the 8 MiB limit")
            self.connection.settimeout(15)
            raw = self.rfile.read(length) if length else b"{}"
            def invalid_constant(value):
                raise ValueError("non-finite JSON numbers are not accepted")
            data = json.loads(raw.decode("utf-8") or "{}", parse_constant=invalid_constant)
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self):
            if not self._local_request():
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            if not self._local_request():
                return
            path = urlparse(self.path).path
            if path == "/api/health":
                # No shared SQL access: health remains responsive during a
                # bounded learning/search request holding the runtime lock.
                self._json(200, {"status": "ok", "activity": dict(state.runtime.activity),
                    "paused": state.runtime.paused, "engine_revision": state.runtime.ops._engine_revision,
                    "accepting_work": state.runtime.resources.accepting_work,
                    "stop_reason": state.runtime.resources.stop_reason})
                return
            if path == "/api/capabilities":
                self._json(200, state.runtime.capabilities())
                return
            if path in ("/", "/index.html"):
                # Bust any Safari/tab cache of the old UNDERSTANDING text panel.
                self.send_response(302)
                self.send_header("Location", "/mind?v=fire3d")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path in ("/mind", "/mind.html"):
                html = (STATIC / "index.html").read_text(encoding="utf-8")
                html = html.replace("__MIND_ASSET_V__", "fire3d")
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path in ("/inspect", "/inspect.html"):
                self._send(200, (STATIC / "inspect.html").read_bytes(), "text/html; charset=utf-8")
                return
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/") :])
                target = (STATIC / rel).resolve()
                if not target.is_relative_to(STATIC.resolve()) or not target.is_file():
                    self._json(404, {"error": "not found"})
                    return
                ctype = "application/octet-stream"
                if target.suffix == ".js":
                    ctype = "application/javascript"
                elif target.suffix == ".css":
                    ctype = "text/css"
                elif target.suffix == ".wasm":
                    ctype = "application/wasm"
                self._send(200, target.read_bytes(), ctype)
                return

            if path in ("/api/status", "/state"):
                with state.lock:
                    snap = state.runtime.snapshot()
                    # Primary cognons are mind-first typed units (expression AST).
                    for c in snap.get("cognons") or []:
                        if "function_str" not in c and c.get("expression") is not None:
                            try:
                                c["function_str"] = ast_to_string(c["expression"])
                            except Exception:
                                c["function_str"] = str(c.get("applicability") or "")
                    for c in snap.get("legacy_binary_cognons") or []:
                        if c.get("function_ast") is not None:
                            c["function_str"] = ast_to_string(c["function_ast"])
                    snap["experiment_log"] = state.experiment_log[-20:]
                    snap["session_id"] = state.session_id
                    snap["application"] = "conversation"
                self._json(200, snap)
                return

            if path == "/api/memory":
                with state.lock:
                    mem = state.runtime.concepts.snapshot()
                    session = parse_qs(urlparse(self.path).query).get("session_id", [None])[0]
                    turns = state.runtime.store.list_turns(400, session_id=session)
                    # Hide engineer bulk-seed dumps from the Talk thread.
                    cleaned = []
                    for turn in turns:
                        ev = turn.get("event") or {}
                        sid = str(ev.get("session_id") or "")
                        src = str(ev.get("source_id") or "")
                        if sid.startswith("engineer") or src in {"world_fabric", "engineer_seed", "engineer_teacher"}:
                            continue
                        cleaned.append(turn)
                    mem["chat_history"] = cleaned[-200:]
                    mem["engine_revision"] = state.runtime.ops._engine_revision
                    mem["learner_revision"] = state.runtime.ops.learner_revision()
                self._json(200, mem)
                return

            if path.startswith("/api/evidence/"):
                with state.lock:
                    evidence = state.runtime.store.get_evidence(unquote(path.rsplit("/", 1)[-1]))
                self._json(200 if evidence else 404, evidence or {"error": "evidence not found"})
                return

            if path == "/api/mind/snapshot":
                with state.lock:
                    self._json(200, state.runtime.mind.snapshot())
                return

            if path in ("/api/backup", "/backup"):
                with state.lock:
                    meta = state.runtime.backup_sqlite()
                self._json(200, meta)
                return

            if path == "/api/resources/reset_session":
                with state.lock:
                    state.runtime.resources.reset_session(reason="api_reset_session")
                    self._json(
                        200,
                        {
                            "ok": True,
                            "max_session_s": state.runtime.resources.max_session_s,
                            "accepting_work": state.runtime.resources.accepting_work,
                        },
                    )
                return

            if path == "/api/ops/status":
                with state.lock:
                    self._json(
                        200,
                        {
                            "engine_revision": state.runtime.ops._engine_revision,
                            "learner_revision": state.runtime.ops.learner_revision(),
                            "evidence_count": state.runtime.store.evidence_count(),
                            "pending_predictions": sum(1 for p in state.runtime.mind.predictions.values() if p.outcome_ms is None),
                            "trace_count": len(state.runtime.ops.traces),
                        },
                    )
                return

            if path.startswith("/cognon/"):
                cid = path.split("/", 2)[-1]
                with state.lock:
                    c = state.runtime.graph.cognons.get(cid)
                    if not c:
                        self._json(404, {"error": "not found"})
                        return
                    fam = state.runtime.kernel.family_report(c.domain_id)
                    deg = c.model_degree
                    gf = fam.get("gf2", {}).get(deg, {})
                    self._json(
                        200,
                        {
                            **c.to_dict(),
                            "function_str": ast_to_string(c.function_ast),
                            "constraint_rank": gf.get("rank"),
                            "remaining_ambiguity": gf.get("remaining"),
                            "family": gf,
                        },
                    )
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._local_request():
                return
            path = urlparse(self.path).path
            try:
                data = self._read_json()
                # --- Mission 3 conversation APIs ---
                if path == "/api/clear_thread":
                    with state.lock:
                        state.runtime.chat_history = []
                        # Also wipe persisted talk turns so refresh doesn't
                        # resurrect engineer dump / old spam into the thread.
                        try:
                            state.runtime.store.conn.execute("DELETE FROM conversation_turns")
                            state.runtime.store.conn.commit()
                        except Exception:
                            pass
                    self._json(200, {"ok": True, "cleared": True})
                    return

                if path in ("/api/interact", "/api/teach", "/command"):
                    text = str(data.get("text") or "").strip()
                    if not text:
                        self._json(400, {"error": "text required"})
                        return
                    if len(text) > 16000:
                        raise ValueError("text exceeds the 16,000 character limit")
                    modality = str(data.get("modality") or "TEXT").upper()
                    session_id = str(data.get("session_id") or state.session_id)
                    with state.lock:
                        turn = state.runtime.handle_interaction(
                            text,
                            session_id=session_id,
                            modality=modality,
                            source_id=str(data.get("source_id") or "founder"),
                        )
                    self._json(200, turn)
                    return

                if path == "/api/correct":
                    text = str(data.get("text") or "").strip()
                    if not text:
                        self._json(400, {"error": "text required"})
                        return
                    if not text.lower().startswith(("actually", "correction:")):
                        text = "Actually, " + text
                    with state.lock:
                        turn = state.runtime.handle_interaction(
                            text,
                            session_id=str(data.get("session_id") or state.session_id),
                            modality="CORRECTION",
                            source_id=str(data.get("source_id") or "founder"),
                        )
                    self._json(200, turn)
                    return

                if path == "/api/ops/teach":
                    text = str(data.get("text") or data.get("utterance") or "").strip()
                    if not text:
                        self._json(400, {"error": "utterance/text required"})
                        return
                    with state.lock:
                        out = state.runtime.ops.teach(
                            text,
                            confirmed_meaning=data.get("confirmed_meaning"),
                            session_id=str(data.get("session_id") or state.session_id),
                        )
                    self._json(200, out)
                    return

                if path == "/api/ops/solve":
                    problem = data.get("problem") or data
                    with state.lock:
                        res = state.runtime.ops.solve(
                            problem,
                            learner_revision=data.get("learner_revision"),
                            budget=float(data.get("budget", 8.0)),
                        )
                        pred_id = None
                        if data.get("commit") and res.status == "ok":
                            pred_id = state.runtime.ops.commit_prediction(
                                problem, res, trace={"source": "api/ops/solve"}
                            )
                    self._json(200, {**res.to_dict(), "prediction_id": pred_id})
                    return

                if path == "/api/ops/observe_outcome":
                    pred_id = str(data.get("prediction_id") or "")
                    if not pred_id:
                        self._json(400, {"error": "prediction_id required"})
                        return
                    with state.lock:
                        try:
                            delta = state.runtime.ops.observe_outcome(
                                pred_id, data.get("outcome", data.get("y"))
                            )
                        except ValueError as e:
                            self._json(400, {"error": str(e)})
                            return
                    self._json(200, delta)
                    return

                if path == "/api/observe":
                    # Sensory / vision observation into shared cognitive path
                    payload = data.get("payload") or data
                    if not isinstance(payload, dict):
                        raise ValueError("observation payload must be an object")
                    kind = str(payload.get("kind") or data.get("kind") or "observation")
                    with state.lock:
                        if kind == "image":
                            result = state.runtime.handle_image(payload,
                                session_id=str(data.get("session_id") or state.session_id))
                            self._json(200, result)
                            return
                        if kind in (
                            "hand_frame",
                            "gesture_episode",
                            "gesture_features",
                            "frame_objects",
                            "visual_frame",
                            "object_episode",
                            "vision",
                        ):
                            result = state.runtime.handle_vision_event(
                                {**payload, "kind": kind},
                                session_id=str(data.get("session_id") or state.session_id),
                            )
                            self._json(200, result)
                            return
                        # binary transition observe (legacy math path)
                        if "state_before" in data and "action" in data and "state_after" in data:
                            report = state.runtime.submit_binary(
                                data.get("domain_id") or "manual",
                                data["state_before"],
                                data["action"],
                                data["state_after"],
                                source=data.get("source") or "ui",
                            )
                            self._json(200, report)
                            return
                    self._json(400, {"error": "unsupported observe payload"})
                    return

                if path in ("/api/research", "/research"):
                    query = str(data.get("query") or "").strip()
                    if not query:
                        self._json(400, {"error": "query required"})
                        return
                    allow_net = data.get("allow_network", False) is True
                    with state.lock:
                        result = state.runtime.handle_research(query, allow_network=allow_net,
                            session_id=str(data.get("session_id") or state.session_id))
                    self._json(200, result)
                    return

                if path == "/api/mind/learn":
                    # General typed discovery — not the fixed 6-input harness
                    pairs = data.get("observations") or []
                    vars_ = data.get("variables") or ["v"]
                    if not isinstance(pairs, list) or not isinstance(vars_, list):
                        raise ValueError("observations and variables must be arrays")
                    allow_lib = bool(data.get("allow_library", True))
                    obs = []
                    for o in pairs:
                        if not isinstance(o, dict) or "y" not in o:
                            raise ValueError("each observation needs an env (or x) and y")
                        env = o.get("env") or {vars_[0]: o.get("x", o.get(vars_[0]))}
                        obs.append((env, o["y"]))
                    if len(obs) < 2:
                        self._json(400, {"error": "need >=2 observations"})
                        return
                    with state.lock:
                        if not state.runtime.resources.check(label="mind_learn"):
                            self._json(429, {"error": state.runtime.resources.stop_reason})
                            return
                        seconds = float(data.get("max_seconds", 8.0))
                        if not math.isfinite(seconds) or not 0 < seconds <= state.runtime.resources.max_action_s:
                            raise ValueError("learning time must fit within the per-action limit")
                        result = state.runtime.learn_numeric(
                            obs,
                            vars_,
                            allow_library=allow_lib,
                            max_seconds=seconds,
                            domain_id=data.get("domain_id"), context=data.get("context"),
                            session_id=str(data.get("session_id") or state.session_id),
                        )
                    self._json(200, result)
                    return

                if path == "/api/mind/snapshot":
                    with state.lock:
                        self._json(200, state.runtime.mind.snapshot())
                    return

                if path == "/api/mind/develop":
                    # One-shot bounded developmental batch (not a recurring scheduler)
                    from cognon_v1.evaluation.overnight import run_overnight_suite

                    with state.lock:
                        if state.runtime.paused:
                            self._json(409, {"error": "runtime paused"})
                            return
                    # run outside lock — CPU bound, no shared mutation of interact store
                    suite = run_overnight_suite()
                    with state.lock:
                        # import measured abstractions into live mind when present
                        for ev in suite.get("transfer", {}).get("transfer_signal", {}).get(
                            "abstraction_events", []
                        ):
                            state.runtime.mind.log_event(ev)
                        state.runtime.last_report = {
                            "kind": "overnight_suite",
                            "summary": {
                                "transfer_B_holdout": suite["transfer"]["B_with_abstractions"][
                                    "holdout_accuracy"
                                ],
                                "transfer_A_holdout": suite["transfer"]["A_fresh"][
                                    "holdout_accuracy"
                                ],
                                "B_used_library": suite["transfer"]["transfer_signal"][
                                    "B_used_library"
                                ],
                                "entity_unresolved_ok": suite["entities"][
                                    "unresolved_when_unknown"
                                ],
                            },
                        }
                    self._json(200, suite)
                    return

                if path == "/api/create":
                    kind = str(data.get("kind") or "drawing").lower()
                    with state.lock:
                        if kind in {"drawing", "music"} and not data.get("program" if kind == "drawing" else "sequence"):
                            prompt = str(data.get("prompt") or "").strip()
                            if not prompt or len(prompt) > 2000:
                                raise ValueError("provide a drawing or music description of 1–2000 characters")
                            text = ((prompt if prompt.lower().startswith(("draw ", "sketch ")) else "draw " + prompt)
                                    if kind == "drawing" else
                                    (prompt if prompt.lower().startswith(("compose ", "play ", "make ")) else "compose melody " + prompt))
                            turn = state.runtime.handle_interaction(text,
                                session_id=str(data.get("session_id") or state.session_id))
                            action = next((a for a in turn["response"]["proposed_actions"] if a.get("kind") == kind), {})
                            self._json(200, {"status": "ok" if action else "needs_information", "kind": kind, **action, **turn})
                            return
                        if kind == "drawing":
                            program = data["program"]
                            if not isinstance(program, list) or not 1 <= len(program) <= 500 or any(not isinstance(o, dict) for o in program):
                                raise ValueError("provide 1–500 declarative drawing operations")
                            result = {
                                "status": "ok",
                                "kind": "drawing",
                                "program": program,
                                "note": "Declarative drawing program — render in browser canvas.",
                            }
                            ev = make_event(modality="DOCUMENT", session_id=str(data.get("session_id") or state.session_id),
                                source_id="user", payload={"kind": "supplied_drawing", "program": program}, provenance={"kind": "user_statement"})
                            result.update(state.runtime._execute_event(ev, lambda e: make_response("Your drawing program is ready to render.",
                                proposed_actions=[{"kind": "drawing", "program": program}], evidence_ids=[e.event_id],
                                derivation={"path": "supplied_render_program"})))
                            self._json(200, result)
                            return
                        if kind == "music":
                            sequence = data["sequence"]
                            if not isinstance(sequence, dict) or not isinstance(sequence.get("notes"), list) or not 1 <= len(sequence["notes"]) <= 32:
                                raise ValueError("provide a bounded sequence of 1–32 notes")
                            result = {
                                "status": "ok",
                                "kind": "music",
                                "sequence": sequence,
                                "note": "Bounded musical sequence — render via Web Audio / WAV.",
                            }
                            ev = make_event(modality="DOCUMENT", session_id=str(data.get("session_id") or state.session_id),
                                source_id="user", payload={"kind": "supplied_music", "sequence": sequence}, provenance={"kind": "user_statement"})
                            result.update(state.runtime._execute_event(ev, lambda e: make_response("Your note sequence is ready to play.",
                                proposed_actions=[{"kind": "music", "sequence": sequence}], evidence_ids=[e.event_id],
                                derivation={"path": "supplied_note_sequence"})))
                            self._json(200, result)
                            return
                        if kind == "experiment":
                            # Bounded math via discovery — not shell
                            from cognon_v1.core.discovery import discover_rational

                            obs = data.get("observations") or []
                            vars_ = data.get("variables") or ["x"]
                            pairs = []
                            for o in obs:
                                env = o.get("env") or {"x": o.get("x", 0)}
                                pairs.append((env, o.get("y", 0)))
                            out = discover_rational(pairs, vars_) if pairs else {
                                "meta": {},
                                "fits": [],
                                "best": None,
                                "note": "Provide observations to run discovery.",
                            }
                            self._json(200, {"status": "ok", "kind": "experiment", "result": out})
                            return
                    self._json(400, {"error": "unsupported create kind"})
                    return

                # --- Legacy math harness endpoints (inspection / evaluation) ---
                if path == "/observe":
                    with state.lock:
                        report = state.runtime.submit_binary(
                            data.get("domain_id") or "manual",
                            data["state_before"],
                            data["action"],
                            data["state_after"],
                            source=data.get("source") or "ui",
                        )
                    self._json(200, report)
                    return
                if path == "/predict":
                    with state.lock:
                        pred = state.runtime.predict(
                            data.get("domain_id") or "manual",
                            data["state_before"],
                            data["action"],
                            mode=data.get("mode"),
                            learn=False,
                        )
                    self._json(200, pred)
                    return
                if path == "/commit_prediction":
                    with state.lock:
                        pred = state.runtime.commit_prediction(
                            data.get("domain_id") or "manual",
                            data["state_before"],
                            data["action"],
                            mode=data.get("mode"),
                        )
                    self._json(200, pred)
                    return
                if path == "/observe_outcome":
                    with state.lock:
                        report = state.runtime.observe_outcome(
                            data["prediction_id"],
                            data["state_after"],
                            source=data.get("source") or "ui",
                        )
                    self._json(200, report)
                    return
                if path == "/pause":
                    with state.lock:
                        state.runtime.paused = bool(data.get("paused", True))
                    self._json(200, {"paused": state.runtime.paused})
                    return
                if path == "/run_experiment":
                    if state.experiment_thread and state.experiment_thread.is_alive():
                        self._json(409, {"error": "experiment already running"})
                        return

                    def worker():
                        try:
                            result = run_all(ROOT / "data" / "eval_runs")
                            with state.lock:
                                state.experiment_log.append(
                                    {
                                        "ok": result["all_passed"],
                                        "summary": [
                                            {"name": r["name"], "passed": r["passed"]}
                                            for r in result["results"]
                                        ],
                                    }
                                )
                        except Exception as e:
                            with state.lock:
                                state.experiment_log.append(
                                    {
                                        "ok": False,
                                        "error": str(e),
                                        "trace": traceback.format_exc(),
                                    }
                                )

                    state.experiment_thread = threading.Thread(target=worker, daemon=True)
                    state.experiment_thread.start()
                    self._json(200, {"status": "started"})
                    return
                if path == "/restart_candidate":
                    with state.lock:
                        db_path = state.runtime.store.path
                        state.runtime.store.close()
                        state.runtime = CognonRuntime(db_path)
                        state.language = LanguageInterface(state.runtime)
                    self._json(200, {"status": "reloaded", "snapshot": state.runtime.snapshot()})
                    return
                self._json(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, UnicodeError) as e:
                self._json(400, {"error": str(e)})
            except PermissionError as e:
                self._json(403, {"error": str(e)})
            except (MemoryError, RuntimeError, TimeoutError) as e:
                self._json(409, {"error": str(e)})
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Request failed. The server log contains the error details."})

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description="Genesis V2 Cognon V1 conversational candidate")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backup-existing", action="store_true", help="Save an online SQLite backup before opening/upgrading an existing database")
    ap.add_argument("--cognon-units", action="store_true", help="Every map unit is a GeneralCognon (no SNN / no concept-primary graph)")
    args = ap.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        ap.error("this private application binds to loopback only")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    if args.backup_existing and args.db.exists():
        backup_dir = args.db.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = backup_dir / f"{args.db.stem}-{stamp}.sqlite"
        source_conn = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        backup_conn = sqlite3.connect(target)
        try:
            source_conn.backup(backup_conn)
        finally:
            source_conn.close()
            backup_conn.close()
        print(f"Pre-open database backup: {target}")
    state = AppState(args.db)
    if args.cognon_units:
        state.runtime.cognon_units_mode = True
        print("COGNON_UNITS_MODE=1 architecture=cognon_units", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"GENESIS V2 (conversation) http://{args.host}:{args.port}/")
    print(f"Inspection panel http://{args.host}:{args.port}/inspect")
    print(f"DB {args.db}")
    print("This process uses only the database above. The separate original Genesis process is not inspected or changed.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        state.runtime.store.close()


if __name__ == "__main__":
    main()
