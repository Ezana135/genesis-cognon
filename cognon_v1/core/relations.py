"""Bounded relational inference with explicit premises and open-world answers."""

from __future__ import annotations

from collections import deque
from typing import Any

from .concepts import ConceptStore, Relation


CONCEPT_OBJECT_TYPES = {
    "IS_A", "LOCATED_IN", "CAUSES", "PART_OF", "SAME_AS", "DIFFERENT_FROM",
    "REQUIRES", "ENABLES", "BEFORE",
}
TRANSITIVE = {"IS_A", "LOCATED_IN", "PART_OF", "BEFORE", "SAME_AS"}
INHERITABLE = {"HAS_PROPERTY", "USED_FOR", "CAN", "REQUIRES", "ENABLES"}


class RelationReasoner:
    """Supplied inference rules; all factual premises are acquired records.

Taxonomy inheritance is a defeasible rule: a nearer explicit denial blocks an
inherited property. Contradictory evidence at the same specificity remains a
conflict. A missing record never supplies negative evidence.

Acquired relation kinds (RelationKindLibrary) may add transitivity that was
never listed in the hardcoded TRANSITIVE set — that is the transfer seam.
"""

    def __init__(self, store: ConceptStore, *, node_budget: int = 512, kinds=None):
        self.store = store
        self.node_budget = node_budget
        self.kinds = kinds

    def is_transitive(self, relation: str) -> bool:
        if relation in TRANSITIVE:
            return True
        if self.kinds is not None and self.kinds.is_transitive(relation):
            return True
        return False

    def is_concept_object(self, relation: str) -> bool:
        if relation in CONCEPT_OBJECT_TYPES:
            return True
        if self.kinds is not None and self.kinds.is_acquired_type(relation):
            return True
        return str(relation).startswith("Rel_")

    def label(self, value: str, is_concept: bool = True) -> str:
        c = self.store.get_concept(value) if is_concept else None
        return c.labels[0] if c and c.labels else value

    def _resolve(self, label: str | None) -> str | None:
        found = self.store.find_by_label(label or "")
        return found[0].concept_id if len(found) == 1 else None

    def _relations(self, **kwargs) -> list[Relation]:
        """Reported source excerpts and uninterpreted notes are not world facts."""
        return [r for r in self.store.active_relations(**kwargs)
                if not r.provenance.get("excluded_from_world_inference")
                and r.context not in {"source_excerpt", "research_fixture", "user_statement"}]

    def _contradictions(self, proof: list[Relation]) -> list[Relation]:
        """Do not silently inherit through a disputed membership/alias edge."""
        out = {}
        for premise in proof:
            for other in self._relations(subject_id=premise.subject_id, type=premise.type,
                                         include_negated=True):
                if (other.object_value == premise.object_value and
                        other.object_is_concept == premise.object_is_concept and
                        other.negated != premise.negated):
                    out[other.relation_id] = other
            if premise.type == "SAME_AS":
                for other in self._relations(type="DIFFERENT_FROM"):
                    if other.object_is_concept and {other.subject_id, other.object_value} == {
                        premise.subject_id, premise.object_value
                    }:
                        out[other.relation_id] = other
        return list(out.values())

    def path(self, start: str, goal: str, relation: str) -> list[Relation] | None:
        if start == goal:
            return [] if relation in {"IS_A", "SAME_AS"} else None
        queue = deque([(start, [])])
        seen = {start}
        while queue and len(seen) <= self.node_budget:
            current, proof = queue.popleft()
            edges = self._relations(subject_id=current, type=relation)
            if relation == "SAME_AS":
                edges += [r for r in self._relations(type=relation)
                          if r.object_is_concept and r.object_value == current]
            for edge in edges:
                if not edge.object_is_concept:
                    continue
                nxt = edge.object_value if edge.subject_id == current else edge.subject_id
                if nxt == goal:
                    return proof + [edge]
                if nxt in seen or not self.is_transitive(relation):
                    continue
                seen.add(nxt)
                queue.append((nxt, proof + [edge]))
        return None

    def _ancestors(self, subject_id: str, inherit: bool) -> list[tuple[str, list[Relation]]]:
        # An alias does not add a taxonomy level: use a zero/one edge walk,
        # so an explicit denial on either alias overrides inherited properties.
        queue = deque([(subject_id, [], 0)])
        seen: set[str] = set()
        out = []
        while queue and len(seen) < self.node_budget:
            current, path, depth = queue.popleft()
            if current in seen:
                continue
            seen.add(current)
            out.append((current, path))
            for edge in self._relations(type="SAME_AS"):
                if edge.object_is_concept and current in {edge.subject_id, edge.object_value}:
                    nxt = edge.object_value if edge.subject_id == current else edge.subject_id
                    if nxt not in seen:
                        queue.appendleft((nxt, path + [edge], depth))
            if inherit:
                for edge in self._relations(subject_id=current, type="IS_A"):
                    if edge.object_is_concept:
                        queue.append((edge.object_value, path + [edge], depth + 1))
        return out

    @staticmethod
    def _trace(proofs: list[list[Relation]], rules: list[str]) -> dict:
        by_id = {r.relation_id: r for proof in proofs for r in proof}
        return {
            "path": "acquired_relations",
            "rules": rules,
            "premises": [{
                "relation_id": r.relation_id, "version": r.version,
                "relation": r.type, "negated": r.negated,
                "evidence_ids": list(r.evidence_ids), "provenance": dict(r.provenance),
            } for r in by_id.values()],
            "evidence_ids": sorted({e for r in by_id.values() for e in r.evidence_ids}),
            "epistemic_status": "conditional_on_recorded_claims",
        }

    def values(self, subject: str, relation: str) -> dict[str, Any]:
        sid = self._resolve(subject)
        if sid is None:
            return {"status": "unknown", "reason": "missing_or_ambiguous_subject",
                    "values": [], "derivation": self._trace([], [])}
        matches: dict[str, tuple[int, list[tuple[Relation, list[Relation]]]]] = {}
        for node, path in self._ancestors(sid, relation in INHERITABLE):
            for edge in self._relations(
                subject_id=node, type=relation, include_negated=True
            ):
                key = self.label(edge.object_value, edge.object_is_concept).casefold()
                depth = sum(edge.type == "IS_A" for edge in path)
                if key not in matches or depth < matches[key][0]:
                    matches[key] = (depth, [])
                if matches[key][0] == depth:
                    matches[key][1].append((edge, path + [edge]))
        values, denied, conflicts, proofs = [], [], [], []
        for _, group in matches.values():
            accepted = [(r, p) for r, p in group if not self._contradictions(p[:-1])]
            positive = [(r, p) for r, p in accepted if not r.negated]
            negative = [(r, p) for r, p in accepted if r.negated]
            label = self.label(group[0][0].object_value, group[0][0].object_is_concept)
            if (positive and negative) or not accepted:
                conflicts.append(label)
            elif positive:
                values.append(label)
            else:
                denied.append(label)
            proofs.extend(p for _, p in group)
            proofs.extend(self._contradictions(p[:-1]) for _, p in group)
        return {
            "status": "conflict" if conflicts else ("known" if values or denied else "unknown"),
            "values": values, "denied": denied, "conflicts": conflicts,
            "referenced_concepts": [sid],
            "derivation": self._trace(proofs, ["direct_fact", "defeasible_IS_A_inheritance"]
                                      if relation in INHERITABLE else ["direct_fact"]),
        }

    def query(self, subject: str, relation: str, obj: str | None = None) -> dict[str, Any]:
        if obj is None:
            return self.values(subject, relation)
        sid = self._resolve(subject)
        if sid is None:
            return {"status": "unknown", "reason": "missing_or_ambiguous_subject",
                    "derivation": self._trace([], [])}
        if relation in INHERITABLE or (
            relation not in CONCEPT_OBJECT_TYPES and not self.is_concept_object(relation)
        ):
            found = self.values(subject, relation)
            target = obj.casefold().strip()
            sets = {key: {v.casefold() for v in found.get(key, [])}
                    for key in ("values", "denied", "conflicts")}
            status = ("conflict" if target in sets["conflicts"] else
                      "yes" if target in sets["values"] else
                      "no" if target in sets["denied"] else "unknown")
            return {**found, "status": status, "target": obj}
        oid = self._resolve(obj)
        if oid is None:
            return {"status": "unknown", "reason": "missing_or_ambiguous_object",
                    "derivation": self._trace([], []), "referenced_concepts": [sid]}
        positive = self.path(sid, oid, relation)
        negative = [r for r in self._relations(
            subject_id=sid, type=relation, include_negated=True
        ) if r.negated and r.object_is_concept and r.object_value == oid]
        if relation == "SAME_AS":
            negative += [r for r in self._relations(type="DIFFERENT_FROM")
                         if r.object_is_concept and {r.subject_id, r.object_value} == {sid, oid}]
        elif relation == "DIFFERENT_FROM" and positive is None:
            positive = next(([r] for r in self._relations(type=relation)
                             if r.object_is_concept and {r.subject_id, r.object_value} == {sid, oid}), None)
        if positive is not None:
            negative += self._contradictions(positive)
        status = ("conflict" if positive is not None and negative else
                  "yes" if positive is not None else "no" if negative else "unknown")
        proofs = ([positive] if positive is not None else []) + [[r] for r in negative]
        rules = ["typed_relation_path" if self.is_transitive(relation) else "direct_fact"]
        if self.kinds is not None and self.kinds.is_acquired_type(relation):
            rules = list(rules) + ["acquired_relation_kind"]
            if self.kinds.is_transitive(relation):
                rules.append("acquired_transitivity")
        return {
            "status": status, "referenced_concepts": [sid, oid],
            "derivation": self._trace(proofs, rules), "target": obj,
        }
