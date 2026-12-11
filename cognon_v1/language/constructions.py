"""Acquire bounded utterance constructions from confirmed semantic examples.

The tokenizer, slot alignment, and typed meaning schema are supplied. Wording,
argument order, and reusable constructions are acquired. No neural language
model is hidden here, and two examples do not establish unrestricted English.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import Any

from ..core.concepts import RELATION_TYPES


QUERY_TYPES = RELATION_TYPES | {
    "DESCRIBE", "LIST_IS_A", "LIST_PROPERTIES", "LIST_CAN", "PARTS_OF",
    "HAS_PART", "CAUSED_BY", "COMPARE",
}
MAX_TOKENS = 96
MAX_SLOT_TOKENS = 16
MAX_MATCHES = 16


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+(?:['’-][\w]+)*|[^\w\s]", text.strip().rstrip(".!?"))


def normalize_meaning(meaning: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(meaning, dict):
        raise ValueError("confirmed_meaning must be an object")
    kind = meaning.get("kind")
    relation = str(meaning.get("relation") or "").upper()
    if kind not in {"teach", "query"}:
        raise ValueError("confirmed meaning kind must be teach or query")
    if relation not in (RELATION_TYPES if kind == "teach" else QUERY_TYPES):
        raise ValueError("confirmed meaning has an unsupported relation")
    subject = meaning.get("subject")
    obj = meaning.get("obj", meaning.get("object"))
    for value in (subject, obj):
        if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 256):
            raise ValueError("semantic arguments must be nonempty text of at most 256 characters")
    if subject is None and relation not in {"LIST_IS_A"}:
        raise ValueError("this meaning needs a subject")
    if kind == "teach" and obj is None:
        raise ValueError("a taught relation needs an object")
    extra = meaning.get("extra") or {}
    if not isinstance(extra, dict) or set(extra) - {"negated", "kind", "owner"}:
        raise ValueError("unsupported confirmed-meaning metadata")
    if "negated" in extra and not isinstance(extra["negated"], bool):
        raise ValueError("negated must be Boolean")
    return {
        "kind": kind, "relation": relation, "subject": subject.strip() if subject else None,
        "obj": obj.strip() if obj else None, "extra": extra,
    }


def _aligned_pattern(utterance: str, meaning: dict) -> tuple[list, dict] | None:
    words = tokens(utterance)
    lower = [w.casefold() for w in words]
    if not words or len(words) > MAX_TOKENS:
        return None
    spans: list[tuple[int, int, str]] = []
    # Align only unambiguous exact semantic spans. Unknown alignment stays an
    # example; it is never guessed into a grammar rule.
    for field in ("subject", "obj"):
        value = meaning.get(field)
        if value is None:
            continue
        parts = [w.casefold() for w in tokens(value)]
        starts = [i for i in range(len(words) - len(parts) + 1)
                  if lower[i:i + len(parts)] == parts]
        if len(starts) != 1 or not parts:
            continue
        start, end = starts[0], starts[0] + len(parts)
        if any(start < old_end and end > old_start for old_start, old_end, _ in spans):
            return None
        spans.append((start, end, field))
    if not spans:
        return None
    spans.sort()
    pattern: list[Any] = []
    cursor = 0
    semantic = dict(meaning)
    for start, end, field in spans:
        pattern.extend(lower[cursor:start])
        pattern.append({"slot": field})
        semantic[field] = {"slot": field}
        cursor = end
    pattern.extend(lower[cursor:])
    if not any(isinstance(p, str) and any(c.isalnum() for c in p) for p in pattern):
        return None
    return pattern, semantic


def _matches(pattern: list, words: list[str]) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    work = 0

    def visit(pi: int, wi: int, bound: dict[str, str]) -> None:
        nonlocal work
        work += 1
        if work > 4096 or len(results) >= MAX_MATCHES:
            return
        if pi == len(pattern):
            if wi == len(words):
                results.append(bound)
            return
        item = pattern[pi]
        if isinstance(item, str):
            if wi < len(words) and words[wi].casefold() == item.casefold():
                visit(pi + 1, wi + 1, bound)
            return
        field = item["slot"]
        for end in range(wi + 1, min(len(words), wi + MAX_SLOT_TOKENS) + 1):
            value = " ".join(words[wi:end])
            if field in bound and bound[field].casefold() != value.casefold():
                continue
            visit(pi + 1, end, {**bound, field: value})

    visit(0, 0, {})
    return results


class ConstructionLearner:
    """Persistent example alignment and conservative typed anti-unification."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS language_examples (
                example_id TEXT PRIMARY KEY, utterance TEXT NOT NULL,
                meaning TEXT NOT NULL, evidence_id TEXT NOT NULL,
                source_id TEXT NOT NULL, signature TEXT, pattern TEXT,
                UNIQUE(evidence_id, utterance)
            );
            CREATE INDEX IF NOT EXISTS language_example_signature ON language_examples(signature);
            CREATE TABLE IF NOT EXISTS language_constructions (
                construction_id TEXT PRIMARY KEY, signature TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL
            );
        """)

    def learn(self, utterance: str, meaning: dict, *, evidence_id: str,
              source_id: str = "user") -> dict:
        normalized = normalize_meaning(meaning)
        if not isinstance(utterance, str) or not utterance.strip() or len(utterance) > 4096:
            raise ValueError("utterance must contain 1 to 4096 characters")
        aligned = _aligned_pattern(utterance, normalized)
        pattern, semantic = aligned if aligned else (None, None)
        signature = json.dumps([pattern, semantic], sort_keys=True) if aligned else None
        example_id = "example_" + hashlib.sha256(
            (evidence_id + "\0" + utterance).encode()
        ).hexdigest()[:24]
        self.conn.execute(
            "INSERT OR IGNORE INTO language_examples VALUES (?,?,?,?,?,?,?)",
            (example_id, utterance, json.dumps(normalized, sort_keys=True), evidence_id,
             source_id, signature, json.dumps(pattern)),
        )
        result = {
            "status": "example_recorded", "example_id": example_id,
            "construction_id": None, "evidence_ids": [evidence_id],
            "scope": "bounded_confirmed_meaning",
        }
        if signature is None:
            result["reason"] = "semantic spans do not align unambiguously"
            return result
        rows = self.conn.execute(
            "SELECT utterance, meaning, evidence_id FROM language_examples WHERE signature=?",
            (signature,),
        ).fetchall()
        unique_examples = {(" ".join(tokens(r[0])).casefold(), r[1]) for r in rows}
        if len(unique_examples) < 2:
            result["reason"] = "a second distinct aligned example is needed for reusable wording"
            return result
        meanings = [json.loads(r[1]) for r in rows]
        variable_fields = {
            field for field in ("subject", "obj")
            if isinstance(semantic.get(field), dict)
            and len({str(m.get(field)).casefold() for m in meanings}) > 1
        }
        if not variable_fields:
            result["reason"] = "examples do not vary a semantic argument"
            return result
        generalized_pattern: list[Any] = []
        generalized_meaning = dict(semantic)
        for item in pattern:
            if isinstance(item, dict) and item["slot"] not in variable_fields:
                generalized_pattern.extend(w.casefold() for w in tokens(meanings[0][item["slot"]]))
                generalized_meaning[item["slot"]] = meanings[0][item["slot"]]
            else:
                generalized_pattern.append(item)
        # Every training observation must remain reconstructible.
        for raw, encoded, _ in rows:
            expected = json.loads(encoded)
            outputs = [self._instantiate(generalized_meaning, bindings)
                       for bindings in _matches(generalized_pattern, tokens(raw))]
            if expected not in outputs:
                result["reason"] = "generalization failed reconstruction"
                return result
        construction_id = "grammar_" + hashlib.sha256(signature.encode()).hexdigest()[:24]
        payload = {
            "construction_id": construction_id, "origin": "acquired",
            "pattern": generalized_pattern, "meaning": generalized_meaning,
            "evidence_ids": sorted({r[2] for r in rows}),
            "example_count": len(unique_examples), "variable_fields": sorted(variable_fields),
            "scope": "confirmed_examples_and_typed_substitution",
        }
        self.conn.execute(
            "INSERT INTO language_constructions VALUES (?,?,?) "
            "ON CONFLICT(signature) DO UPDATE SET payload=excluded.payload",
            (construction_id, signature, json.dumps(payload, sort_keys=True)),
        )
        return {**result, "status": "construction_acquired",
                "construction_id": construction_id, "evidence_ids": payload["evidence_ids"],
                "variable_fields": sorted(variable_fields), "example_count": len(unique_examples)}

    @staticmethod
    def _instantiate(semantic: dict, bindings: dict[str, str]) -> dict:
        return {key: bindings[value["slot"]] if isinstance(value, dict) and "slot" in value else value
                for key, value in semantic.items()}

    def interpret(self, utterance: str) -> list[dict]:
        words = tokens(utterance)
        if len(words) > MAX_TOKENS:
            return []
        results: list[dict] = []
        for row in self.conn.execute("SELECT payload FROM language_constructions ORDER BY construction_id"):
            c = json.loads(row[0])
            for bindings in _matches(c["pattern"], words):
                meaning = self._instantiate(c["meaning"], bindings)
                results.append({**meaning, "origin": "acquired",
                                "construction_id": c["construction_id"],
                                "evidence_ids": c["evidence_ids"], "bindings": bindings})
        # Exact examples are remembered, but are not counted as generalization.
        normalized_text = " ".join(words).casefold()
        for raw, encoded, evidence_id in self.conn.execute(
            "SELECT utterance,meaning,evidence_id FROM language_examples"
        ):
            if " ".join(tokens(raw)).casefold() == normalized_text:
                results.append({**json.loads(encoded), "origin": "confirmed_example",
                                "construction_id": None, "evidence_ids": [evidence_id]})
        return results[:64]

    def snapshot(self) -> dict:
        return {
            "example_count": self.conn.execute("SELECT count(*) FROM language_examples").fetchone()[0],
            "constructions": [json.loads(r[0]) for r in self.conn.execute(
                "SELECT payload FROM language_constructions ORDER BY construction_id")],
        }
