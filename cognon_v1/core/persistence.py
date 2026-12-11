"""SQLite persistence for the isolated Cognon V1 candidate."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY,
    domain_id TEXT NOT NULL,
    sequence_number INTEGER NOT NULL,
    state_before TEXT NOT NULL,
    action TEXT NOT NULL,
    state_after TEXT NOT NULL,
    source TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    schema_version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    observation_id TEXT,
    domain_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS constraint_bases (
    id TEXT PRIMARY KEY,
    domain_id TEXT NOT NULL,
    field TEXT NOT NULL,
    degree INTEGER NOT NULL,
    conflict_mask INTEGER NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS constraint_rows (
    basis_id TEXT NOT NULL,
    pivot_index INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (basis_id, pivot_index)
);

CREATE TABLE IF NOT EXISTS cognons (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cognon_versions (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (id, version)
);

CREATE TABLE IF NOT EXISTS connections (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS function_library (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS function_bindings (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbol_groundings (
    symbol TEXT PRIMARY KEY,
    referent TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS structural_events (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cognitive_evidence (
    evidence_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cognitive_traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS conversation_session_time
ON conversation_turns(session_id, timestamp_ms);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # ThreadingHTTPServer handlers run on worker threads; serialize via AppState.lock.
        self.conn = sqlite3.connect(
            str(self.path), isolation_level=None, check_same_thread=False
        )
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(DDL)
        cur = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'")
        row = cur.fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        elif int(row[0]) != SCHEMA_VERSION:
            raise RuntimeError(
                f"experimental DB schema_version {row[0]} != {SCHEMA_VERSION}"
            )

    def close(self) -> None:
        self.conn.close()

    def get_meta(self, key: str) -> str | None:
        cur = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,))
        row = cur.fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            (key, value),
        )

    def begin(self) -> None:
        self.conn.execute("BEGIN IMMEDIATE")

    def commit(self) -> None:
        self.conn.execute("COMMIT")

    def rollback(self) -> None:
        self.conn.execute("ROLLBACK")

    @contextmanager
    def transaction(self):
        """Nestable transaction: never commits a caller's outer transaction."""
        name = "tx_" + uuid.uuid4().hex
        self.conn.execute(f"SAVEPOINT {name}")
        try:
            yield
            self.conn.execute(f"RELEASE SAVEPOINT {name}")
        except BaseException:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
            self.conn.execute(f"RELEASE SAVEPOINT {name}")
            raise

    def save_evidence(self, record: dict[str, Any]) -> None:
        """Idempotent immutable input journal; an ID cannot acquire new content."""
        record = json.loads(json.dumps(record, default=str))
        old = self.get_evidence(record["evidence_id"])
        if old is not None:
            if old["event"] != record["event"] or old["kind"] != record["kind"]:
                raise ValueError("evidence ID already records a different event")
            return
        self.conn.execute(
            "INSERT INTO cognitive_evidence(evidence_id, kind, payload) VALUES (?, ?, ?)",
            (record["evidence_id"], record["kind"], json.dumps(record, default=str)),
        )

    def get_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT payload FROM cognitive_evidence WHERE evidence_id=?", (evidence_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def evidence_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM cognitive_evidence").fetchone()[0])

    def save_trace(self, trace: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO cognitive_traces(payload) VALUES (?)", (json.dumps(trace, default=str),)
        )

    def list_traces(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT payload FROM cognitive_traces ORDER BY trace_id DESC LIMIT ?",
            (max(0, min(int(limit), 1000)),),
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def save_turn(self, turn: dict[str, Any]) -> None:
        event = turn["event"]
        self.conn.execute(
            "INSERT INTO conversation_turns(event_id,session_id,timestamp_ms,payload) VALUES(?,?,?,?)",
            (event["event_id"], event.get("session_id", "legacy"), event.get("timestamp_ms", 0), json.dumps(turn, default=str)),
        )

    def list_turns(self, limit: int = 200, session_id: str | None = None) -> list[dict[str, Any]]:
        where, args = ("WHERE session_id=?", [session_id]) if session_id is not None else ("", [])
        rows = self.conn.execute(
            f"SELECT payload FROM conversation_turns {where} ORDER BY timestamp_ms DESC, rowid DESC LIMIT ?",
            (*args, max(0, min(int(limit), 1000))),
        ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def import_legacy_turns(self) -> None:
        """Recover existing conversation data without fabricating missing revisions."""
        if not self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='interaction_log'"
        ).fetchone():
            return
        if self.get_meta("conversation_import_v1") == "done":
            return
        with self.transaction():
            for row in self.conn.execute("SELECT payload FROM interaction_log ORDER BY rowid"):
                turn = json.loads(row[0])
                event = turn.get("event") or {}
                if not event.get("event_id") or not isinstance(turn.get("response"), dict):
                    continue
                turn["engine_revision"] = turn.get("engine_revision", "unrecorded_legacy")
                turn["learner_revision"] = turn.get("learner_revision", "unrecorded_legacy")
                if self.conn.execute("SELECT 1 FROM conversation_turns WHERE event_id=?", (event["event_id"],)).fetchone():
                    continue
                self.save_turn(turn)
            self.set_meta("conversation_import_v1", "done")

    def get_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT payload FROM predictions WHERE id=?", (prediction_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def pending_predictions(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute("SELECT id,payload FROM predictions WHERE observation_id IS NULL").fetchall()
        return {row[0]: json.loads(row[1]) for row in rows}

    def observation_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])

    def save_observation(self, obs_dict: dict[str, Any]) -> None:
        try:
            self.conn.execute(
                """
                INSERT INTO observations(
                    id, domain_id, sequence_number, state_before, action,
                    state_after, source, timestamp, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs_dict["id"],
                    obs_dict["domain_id"],
                    obs_dict["sequence_number"],
                    json.dumps(list(obs_dict["state_before"])),
                    json.dumps(list(obs_dict["action"])),
                    json.dumps(list(obs_dict["state_after"])),
                    obs_dict["source"],
                    obs_dict["timestamp"],
                    obs_dict["schema_version"],
                ),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError(f"duplicate observation id {obs_dict['id']}") from e

    def observation_exists(self, obs_id: str) -> bool:
        cur = self.conn.execute("SELECT 1 FROM observations WHERE id=?", (obs_id,))
        return cur.fetchone() is not None

    def list_observations(self, domain_id: str | None = None) -> list[dict[str, Any]]:
        if domain_id:
            cur = self.conn.execute(
                "SELECT id, domain_id, sequence_number, state_before, action, state_after, source, timestamp, schema_version FROM observations WHERE domain_id=? ORDER BY sequence_number",
                (domain_id,),
            )
        else:
            cur = self.conn.execute(
                "SELECT id, domain_id, sequence_number, state_before, action, state_after, source, timestamp, schema_version FROM observations ORDER BY sequence_number"
            )
        rows = []
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r[0],
                    "domain_id": r[1],
                    "sequence_number": r[2],
                    "state_before": tuple(json.loads(r[3])),
                    "action": tuple(json.loads(r[4])),
                    "state_after": tuple(json.loads(r[5])),
                    "source": r[6],
                    "timestamp": r[7],
                    "schema_version": r[8],
                }
            )
        return rows

    def save_prediction(self, pred: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO predictions(id, observation_id, domain_id, payload, timestamp) VALUES (?, ?, ?, ?, ?)",
            (
                pred["id"],
                pred.get("observation_id"),
                pred["domain_id"],
                json.dumps(pred),
                pred.get("timestamp") or "",
            ),
        )

    def replace_cognons(self, cognons: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM cognons")
        for c in cognons:
            self.conn.execute(
                "INSERT INTO cognons(id, payload) VALUES (?, ?)",
                (c["id"], json.dumps(c)),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO cognon_versions(id, version, payload) VALUES (?, ?, ?)",
                (c["id"], c["version"], json.dumps(c)),
            )

    def load_cognons(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT payload FROM cognons")
        return [json.loads(r[0]) for r in cur.fetchall()]

    def replace_connections(self, conns: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM connections")
        for c in conns:
            self.conn.execute(
                "INSERT INTO connections(payload) VALUES (?)", (json.dumps(c),)
            )

    def load_connections(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT payload FROM connections")
        return [json.loads(r[0]) for r in cur.fetchall()]

    def save_constraint_basis(self, basis_id: str, domain_id: str, field: str, degree: int, conflict_mask: int, payload: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO constraint_bases(id, domain_id, field, degree, conflict_mask, payload) VALUES (?, ?, ?, ?, ?, ?)",
            (basis_id, domain_id, field, degree, conflict_mask, json.dumps(payload)),
        )
        self.conn.execute("DELETE FROM constraint_rows WHERE basis_id=?", (basis_id,))
        for pivot, row in payload.get("rows", {}).items():
            self.conn.execute(
                "INSERT INTO constraint_rows(basis_id, pivot_index, payload) VALUES (?, ?, ?)",
                (basis_id, int(pivot), json.dumps(row)),
            )

    def load_constraint_bases(self) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT id, domain_id, field, degree, conflict_mask, payload FROM constraint_bases"
        )
        out = []
        for r in cur.fetchall():
            payload = json.loads(r[5])
            out.append(
                {
                    "id": r[0],
                    "domain_id": r[1],
                    "field": r[2],
                    "degree": r[3],
                    "conflict_mask": r[4],
                    "payload": payload,
                }
            )
        return out

    def append_structural_event(self, event: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO structural_events(payload) VALUES (?)", (json.dumps(event),)
        )

    def list_structural_events(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT payload FROM structural_events ORDER BY rowid")
        return [json.loads(r[0]) for r in cur.fetchall()]

    def set_symbol(self, symbol: str, referent: str, source: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO symbol_groundings(symbol, referent, source) VALUES (?, ?, ?)",
            (symbol, referent, source),
        )

    def get_symbols(self) -> dict[str, dict[str, str]]:
        cur = self.conn.execute("SELECT symbol, referent, source FROM symbol_groundings")
        return {r[0]: {"referent": r[1], "source": r[2]} for r in cur.fetchall()}

    def save_evaluation(self, run_id: str, payload: dict[str, Any], results: list[dict[str, Any]]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO evaluation_runs(id, payload) VALUES (?, ?)",
            (run_id, json.dumps(payload)),
        )
        for res in results:
            self.conn.execute(
                "INSERT INTO evaluation_results(run_id, payload) VALUES (?, ?)",
                (run_id, json.dumps(res)),
            )

    def replace_function_library(self, functions: list[dict], bindings: list[dict]) -> None:
        self.conn.execute("DELETE FROM function_library")
        self.conn.execute("DELETE FROM function_bindings")
        for f in functions:
            self.conn.execute(
                "INSERT INTO function_library(id, payload) VALUES (?, ?)",
                (f["id"], json.dumps(f)),
            )
        for b in bindings:
            self.conn.execute(
                "INSERT INTO function_bindings(payload) VALUES (?)", (json.dumps(b),)
            )
