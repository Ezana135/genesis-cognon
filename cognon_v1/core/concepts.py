"""Grounded concepts and typed relationships (Mission 3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import json
import sqlite3
import uuid


RELATION_TYPES = {
    "IS_A",
    "HAS_PROPERTY",
    "PART_OF",
    "OWNED_BY",
    "LOCATED_IN",
    "USED_FOR",
    "CAUSES",
    "OBSERVED_WITH",
    "SAME_AS",
    "DIFFERENT_FROM",
    "HAS_LABEL",
    "NAMED",
    "REQUIRES",
    "ENABLES",
    "BEFORE",
    "CAN",
    "MEANS",
}


@dataclass
class Concept:
    concept_id: str
    labels: list
    modality_bindings: list = field(default_factory=list)
    properties: list = field(default_factory=list)
    relationships: list = field(default_factory=list)  # list of relation dict ids or inline
    evidence_ids: list = field(default_factory=list)
    predictive_cognons: list = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Concept":
        return cls(
            concept_id=str(d["concept_id"]),
            labels=list(d.get("labels") or []),
            modality_bindings=list(d.get("modality_bindings") or []),
            properties=list(d.get("properties") or []),
            relationships=list(d.get("relationships") or []),
            evidence_ids=list(d.get("evidence_ids") or []),
            predictive_cognons=list(d.get("predictive_cognons") or []),
            version=int(d.get("version") or 1),
        )


@dataclass
class Relation:
    relation_id: str
    type: str
    subject_id: str
    object_value: str  # concept_id or literal
    object_is_concept: bool
    context: str
    evidence_ids: list
    provenance: dict
    uncertainty: str
    active: bool = True
    version: int = 1
    negated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Relation":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class ConceptStore:
    """Persistent concept/relation memory in the experimental SQLite DB."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._acquired_types: set[str] = set()
        self._init()

    def allow_acquired_types(self, type_ids: set[str] | list[str]) -> None:
        """Permit relation types acquired from experience (not in RELATION_TYPES)."""
        self._acquired_types |= {str(t) for t in type_ids if t}

    def _init(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS concepts (
                concept_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS relations (
                relation_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interaction_log (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS concept_labels (
                label_norm TEXT NOT NULL, concept_id TEXT NOT NULL,
                PRIMARY KEY(label_norm, concept_id)
            );
            CREATE TABLE IF NOT EXISTS relation_index (
                relation_id TEXT PRIMARY KEY, subject_id TEXT NOT NULL,
                type TEXT NOT NULL, active INTEGER NOT NULL, negated INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS relation_lookup
                ON relation_index(subject_id,type,active,negated);
            """
        )
        # Rebuild the small secondary indexes for databases from earlier builds.
        for concept in self.all_concepts():
            self._index_concept(concept)
        for (payload,) in self.conn.execute("SELECT payload FROM relations").fetchall():
            self._index_relation(Relation.from_dict(json.loads(payload)))

    def _index_concept(self, concept: Concept) -> None:
        self.conn.execute("DELETE FROM concept_labels WHERE concept_id=?", (concept.concept_id,))
        self.conn.executemany(
            "INSERT OR IGNORE INTO concept_labels VALUES (?,?)",
            [(str(label).strip().casefold(), concept.concept_id) for label in concept.labels],
        )

    def _index_relation(self, rel: Relation) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO relation_index VALUES (?,?,?,?,?)",
            (rel.relation_id, rel.subject_id, rel.type, int(rel.active), int(rel.negated)),
        )

    def upsert_concept(self, concept: Concept) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO concepts(concept_id, payload) VALUES (?, ?)",
            (concept.concept_id, json.dumps(concept.to_dict())),
        )
        self._index_concept(concept)

    def get_concept(self, concept_id: str) -> Concept | None:
        cur = self.conn.execute(
            "SELECT payload FROM concepts WHERE concept_id=?", (concept_id,)
        )
        row = cur.fetchone()
        return Concept.from_dict(json.loads(row[0])) if row else None

    def find_by_label(self, label: str) -> list[Concept]:
        if not isinstance(label, str):
            return []
        cur = self.conn.execute(
            "SELECT c.payload FROM concept_labels l JOIN concepts c "
            "ON c.concept_id=l.concept_id WHERE l.label_norm=? ORDER BY c.concept_id",
            (label.strip().casefold(),),
        )
        return [Concept.from_dict(json.loads(row[0])) for row in cur]

    def all_concepts(self) -> list[Concept]:
        cur = self.conn.execute("SELECT payload FROM concepts")
        return [Concept.from_dict(json.loads(r[0])) for r in cur.fetchall()]

    def upsert_relation(self, rel: Relation) -> None:
        allowed = RELATION_TYPES | self._acquired_types
        if rel.type not in allowed and not str(rel.type).startswith("Rel_"):
            raise ValueError(f"unsupported relation type {rel.type}")
        if str(rel.type).startswith("Rel_"):
            self._acquired_types.add(rel.type)
        self.conn.execute(
            "INSERT OR REPLACE INTO relations(relation_id, payload) VALUES (?, ?)",
            (rel.relation_id, json.dumps(rel.to_dict())),
        )
        self._index_relation(rel)

    def get_relation(self, relation_id: str) -> Relation | None:
        cur = self.conn.execute(
            "SELECT payload FROM relations WHERE relation_id=?", (relation_id,)
        )
        row = cur.fetchone()
        return Relation.from_dict(json.loads(row[0])) if row else None

    def active_relations(
        self, *, subject_id: str | None = None, type: str | None = None,
        include_negated: bool = False
    ) -> list[Relation]:
        out = []
        conditions = ["i.active=1"]
        params: list[Any] = []
        if subject_id is not None:
            conditions.append("i.subject_id=?")
            params.append(subject_id)
        if type is not None:
            conditions.append("i.type=?")
            params.append(type)
        if not include_negated:
            conditions.append("i.negated=0")
        cur = self.conn.execute(
            "SELECT r.payload FROM relations r JOIN relation_index i "
            "ON r.relation_id=i.relation_id WHERE " + " AND ".join(conditions) +
            " ORDER BY r.rowid", params,
        )
        for (payload,) in cur.fetchall():
            r = Relation.from_dict(json.loads(payload))
            if not r.active:
                continue
            if subject_id and r.subject_id != subject_id:
                continue
            if type and r.type != type:
                continue
            out.append(r)
        return out

    def deactivate_relations(
        self, *, subject_id: str, type: str, evidence_id: str,
        object_value: str | None = None, source_id: str | None = None,
        negated: bool | None = None
    ) -> list[str]:
        changed = []
        for r in self.active_relations(subject_id=subject_id, type=type, include_negated=True):
            if object_value is not None and r.object_value != object_value:
                continue
            if negated is not None and r.negated != negated:
                continue
            if source_id is not None and r.provenance.get("source_id") not in {None, source_id}:
                continue
            r.active = False
            r.version += 1
            r.evidence_ids = list(r.evidence_ids) + [evidence_id]
            self.upsert_relation(r)
            changed.append(r.relation_id)
        return changed

    def ensure_labeled_concept(self, label: str, evidence_id: str) -> Concept:
        found = self.find_by_label(label)
        if found:
            c = found[0]
            if evidence_id not in c.evidence_ids:
                c.evidence_ids.append(evidence_id)
                c.version += 1
                self.upsert_concept(c)
            return c
        c = Concept(
            concept_id="concept_" + str(uuid.uuid4())[:8],
            labels=[label],
            evidence_ids=[evidence_id],
        )
        self.upsert_concept(c)
        return c

    def log_interaction(self, payload: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO interaction_log(payload) VALUES (?)",
            (json.dumps(payload),),
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "concepts": [c.to_dict() for c in self.all_concepts()],
            "relations": [r.to_dict() for r in self.active_relations(include_negated=True)],
        }
