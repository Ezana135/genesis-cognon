"""Acquire new relation KINDS from experience — not from RELATION_TYPES enums.

This is the narrow scientific seam the Cognon app was missing:
  experience of edges with a novel surface form
    → register an acquired kind (not pre-programmed)
    → induce structural properties (e.g. transitivity) from chain completions
    → transfer that property to a materially different entity set

Hardcoded RELATION_TYPES / TRANSITIVE sets are the negative control baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import hashlib
import json
import sqlite3
import time


def kind_id_for_surface(surface: str) -> str:
    norm = (surface or "").strip().casefold()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    return f"Rel_{digest}"


@dataclass
class AcquiredRelationKind:
    kind_id: str
    surface: str
    transitive: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    supporting_chains: int = 0
    origin: str = "acquired_from_experience"
    created_ms: int = 0
    induced_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AcquiredRelationKind":
        return cls(
            kind_id=str(d["kind_id"]),
            surface=str(d["surface"]),
            transitive=bool(d.get("transitive")),
            evidence_ids=list(d.get("evidence_ids") or []),
            supporting_chains=int(d.get("supporting_chains") or 0),
            origin=str(d.get("origin") or "acquired_from_experience"),
            created_ms=int(d.get("created_ms") or 0),
            induced_ms=int(d.get("induced_ms") or 0),
        )


class RelationKindLibrary:
    """Persistent library of relation kinds acquired from experience."""

    # Minimum distinct completed chains before inducing transitivity.
    MIN_CHAINS_FOR_TRANSITIVE = 2

    def __init__(self, conn: sqlite3.Connection, *, allow_induce: bool = True) -> None:
        self.conn = conn
        self.allow_induce = allow_induce
        self._init()

    def _init(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS acquired_relation_kinds (
                kind_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS acquired_relation_edges (
                edge_id TEXT PRIMARY KEY,
                kind_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                object_id TEXT NOT NULL,
                evidence_id TEXT NOT NULL,
                created_ms INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS acquired_relation_chains (
                chain_id TEXT PRIMARY KEY,
                kind_id TEXT NOT NULL,
                a TEXT NOT NULL,
                b TEXT NOT NULL,
                c TEXT NOT NULL,
                evidence_ids TEXT NOT NULL,
                created_ms INTEGER NOT NULL
            )
            """
        )
        # Do not commit here — ConceptStore/runtime own the connection transaction.

    def get(self, kind_id: str) -> AcquiredRelationKind | None:
        row = self.conn.execute(
            "SELECT payload FROM acquired_relation_kinds WHERE kind_id=?",
            (kind_id,),
        ).fetchone()
        return AcquiredRelationKind.from_dict(json.loads(row[0])) if row else None

    def by_surface(self, surface: str) -> AcquiredRelationKind | None:
        return self.get(kind_id_for_surface(surface))

    def all_kinds(self) -> list[AcquiredRelationKind]:
        rows = self.conn.execute("SELECT payload FROM acquired_relation_kinds").fetchall()
        return [AcquiredRelationKind.from_dict(json.loads(r[0])) for r in rows]

    def known_kind_ids(self) -> set[str]:
        return {k.kind_id for k in self.all_kinds()}

    def is_acquired_type(self, type_name: str) -> bool:
        return bool(type_name) and (
            type_name in self.known_kind_ids() or type_name.startswith("Rel_")
        )

    def is_transitive(self, type_name: str) -> bool:
        kind = self.get(type_name)
        return bool(kind and kind.transitive)

    def ensure_kind(self, surface: str, evidence_id: str) -> AcquiredRelationKind:
        kid = kind_id_for_surface(surface)
        existing = self.get(kid)
        if existing:
            if evidence_id and evidence_id not in existing.evidence_ids:
                existing.evidence_ids.append(evidence_id)
                self._save(existing)
            return existing
        kind = AcquiredRelationKind(
            kind_id=kid,
            surface=surface.strip().casefold(),
            transitive=False,
            evidence_ids=[evidence_id] if evidence_id else [],
            created_ms=int(time.time() * 1000),
        )
        self._save(kind)
        return kind

    def _save(self, kind: AcquiredRelationKind) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO acquired_relation_kinds(kind_id, payload) VALUES (?, ?)",
            (kind.kind_id, json.dumps(kind.to_dict())),
        )

    def observe_edge(
        self,
        *,
        surface: str,
        subject_id: str,
        object_id: str,
        evidence_id: str,
    ) -> dict[str, Any]:
        """Record an experienced edge under an acquired (or newly created) kind."""
        kind = self.ensure_kind(surface, evidence_id)
        edge_id = f"edge_{kind.kind_id}_{subject_id}_{object_id}"
        now = int(time.time() * 1000)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO acquired_relation_edges
            (edge_id, kind_id, subject_id, object_id, evidence_id, created_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (edge_id, kind.kind_id, subject_id, object_id, evidence_id, now),
        )
        induced = self._maybe_induce_transitivity(kind.kind_id, evidence_id)
        kind = self.get(kind.kind_id) or kind
        return {
            "kind_id": kind.kind_id,
            "surface": kind.surface,
            "transitive": kind.transitive,
            "edge_id": edge_id,
            "induced": induced,
            "supporting_chains": kind.supporting_chains,
            "origin": kind.origin,
            "was_preprogrammed_type": False,
        }

    def _edges(self, kind_id: str) -> list[tuple[str, str, str]]:
        rows = self.conn.execute(
            "SELECT subject_id, object_id, evidence_id FROM acquired_relation_edges WHERE kind_id=?",
            (kind_id,),
        ).fetchall()
        return [(a, b, e) for a, b, e in rows]

    def _maybe_induce_transitivity(self, kind_id: str, evidence_id: str) -> dict[str, Any] | None:
        if not self.allow_induce:
            return None
        kind = self.get(kind_id)
        if kind is None:
            return None
        edges = self._edges(kind_id)
        # Map subject -> list of (object, evidence)
        forward: dict[str, list[tuple[str, str]]] = {}
        edge_set = set()
        for s, o, e in edges:
            forward.setdefault(s, []).append((o, e))
            edge_set.add((s, o))
        new_chains = 0
        for a, mids in forward.items():
            for b, e_ab in mids:
                for c, e_bc in forward.get(b, []):
                    if a == c:
                        continue
                    if (a, c) not in edge_set:
                        continue
                    # Completed chain a→b→c with direct a→c also experienced.
                    e_ac = next(e for s, o, e in edges if s == a and o == c)
                    chain_id = f"chain_{kind_id}_{a}_{b}_{c}"
                    exists = self.conn.execute(
                        "SELECT 1 FROM acquired_relation_chains WHERE chain_id=?",
                        (chain_id,),
                    ).fetchone()
                    if exists:
                        continue
                    self.conn.execute(
                        """
                        INSERT INTO acquired_relation_chains
                        (chain_id, kind_id, a, b, c, evidence_ids, created_ms)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chain_id,
                            kind_id,
                            a,
                            b,
                            c,
                            json.dumps([e_ab, e_bc, e_ac, evidence_id]),
                            int(time.time() * 1000),
                        ),
                    )
                    new_chains += 1
        count = self.conn.execute(
            "SELECT COUNT(*) FROM acquired_relation_chains WHERE kind_id=?",
            (kind_id,),
        ).fetchone()[0]
        kind.supporting_chains = int(count)
        induced_now = False
        if (
            not kind.transitive
            and kind.supporting_chains >= self.MIN_CHAINS_FOR_TRANSITIVE
        ):
            kind.transitive = True
            kind.induced_ms = int(time.time() * 1000)
            if evidence_id and evidence_id not in kind.evidence_ids:
                kind.evidence_ids.append(evidence_id)
            induced_now = True
        self._save(kind)
        if not induced_now and not new_chains:
            return None
        return {
            "property": "transitive",
            "induced": induced_now,
            "supporting_chains": kind.supporting_chains,
            "kind_id": kind.kind_id,
            "surface": kind.surface,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "kinds": [k.to_dict() for k in self.all_kinds()],
            "allow_induce": self.allow_induce,
            "min_chains_for_transitive": self.MIN_CHAINS_FOR_TRANSITIVE,
        }
