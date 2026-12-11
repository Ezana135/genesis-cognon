"""Spreading activation over acquired concepts — the mind's fire path.

Not a teach/ask quiz. A query lights related relations; weak light is an
unknown gap the mind tries to close.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .concepts import ConceptStore


REL_WEIGHT = {
    "IS_A": 1.0,
    "MEANS": 1.2,
    "HAS_PROPERTY": 0.7,
    "USED_FOR": 0.9,
    "CAN": 0.8,
    "REQUIRES": 0.8,
    "ENABLES": 0.7,
    "CAUSES": 1.0,
    "PART_OF": 0.9,
    "LOCATED_IN": 0.7,
    "BEFORE": 0.5,
    "SAME_AS": 1.0,
    "OWNED_BY": 0.6,
}

PHRASE = {
    "IS_A": "is a",
    "MEANS": "means",
    "HAS_PROPERTY": "is/has",
    "USED_FOR": "is used for",
    "CAN": "can",
    "REQUIRES": "requires",
    "ENABLES": "enables",
    "CAUSES": "causes",
    "PART_OF": "is part of",
    "LOCATED_IN": "is in",
    "BEFORE": "comes before",
    "SAME_AS": "is the same as",
    "OWNED_BY": "belongs to",
}


@dataclass
class FiredEdge:
    subject: str
    relation: str
    obj: str
    weight: float
    depth: int

    def line(self) -> str:
        phrase = PHRASE.get(self.relation, self.relation.lower().replace("_", " "))
        if self.relation == "IS_A":
            art = "an" if self.obj[:1].lower() in "aeiou" else "a"
            return f"{self.subject} is {art} {self.obj}"
        return f"{self.subject} {phrase} {self.obj}"


@dataclass
class ActivationResult:
    query: str
    seeds: list[str] = field(default_factory=list)
    fired: list[FiredEdge] = field(default_factory=list)
    activation: dict[str, float] = field(default_factory=dict)
    unknown: bool = False
    gap: str = ""
    pursuit: list[str] = field(default_factory=list)

    def strength(self) -> float:
        if not self.fired:
            return 0.0
        return sum(e.weight / (1 + e.depth) for e in self.fired)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "seeds": self.seeds,
            "strength": self.strength(),
            "unknown": self.unknown,
            "gap": self.gap,
            "pursuit": self.pursuit,
            "fired": [e.line() for e in self.fired[:24]],
            "activation_top": sorted(
                self.activation.items(), key=lambda kv: -kv[1]
            )[:12],
        }


class ActivationEngine:
    def __init__(self, store: ConceptStore, *, hop_budget: int = 3, node_budget: int = 80):
        self.store = store
        self.hop_budget = hop_budget
        self.node_budget = node_budget
        self.open_gaps: dict[str, dict[str, Any]] = {}

    def _label(self, concept_id: str) -> str:
        c = self.store.get_concept(concept_id)
        if c and c.labels:
            return c.labels[0]
        return concept_id

    def _seed_ids(self, terms: list[str]) -> list[str]:
        ids = []
        for term in terms:
            found = self.store.find_by_label(term)
            if found:
                ids.append(found[0].concept_id)
        return ids

    def activate(self, query: str, terms: list[str]) -> ActivationResult:
        result = ActivationResult(query=query, seeds=list(terms))
        seed_ids = self._seed_ids(terms)
        if not seed_ids:
            result.unknown = True
            result.gap = f"no acquired concept for {', '.join(terms) or query!r}"
            result.pursuit = [
                f"need experience or relation that settles what {terms[0] if terms else query} is",
                "seek a definition, cause, kind, or use that would fire",
            ]
            key = (terms[0] if terms else query).casefold()
            self.open_gaps[key] = {
                "gap": result.gap,
                "query": query,
                "terms": terms,
                "status": "open",
            }
            return result

        # BFS spreading activation
        act: dict[str, float] = {sid: 1.0 for sid in seed_ids}
        queue = [(sid, 0) for sid in seed_ids]
        seen_edges: set[str] = set()
        fired: list[FiredEdge] = []
        visited = 0
        while queue and visited < self.node_budget:
            cid, depth = queue.pop(0)
            visited += 1
            if depth >= self.hop_budget:
                continue
            for rel in self.store.active_relations(subject_id=cid):
                if rel.type in {"HAS_LABEL", "NAMED"}:
                    continue
                w = REL_WEIGHT.get(rel.type, 0.4) * act.get(cid, 0.0) / (1 + depth)
                if w < 0.08:
                    continue
                if rel.object_is_concept:
                    obj_lab = self._label(rel.object_value)
                    nxt = rel.object_value
                else:
                    obj_lab = str(rel.object_value)
                    nxt = None
                edge_key = f"{cid}:{rel.type}:{rel.object_value}:{rel.negated}"
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                if rel.negated:
                    continue
                subj = self._label(cid)
                fired.append(FiredEdge(subj, rel.type, obj_lab, w, depth))
                if nxt is not None:
                    bleed = act.get(cid, 0.0) * 0.55
                    if bleed > act.get(nxt, 0.0):
                        act[nxt] = bleed
                        queue.append((nxt, depth + 1))
            # reverse edges: things that point at this concept
            for rel in self.store.active_relations():
                if not rel.object_is_concept or rel.object_value != cid:
                    continue
                if rel.type in {"HAS_LABEL", "NAMED"} or rel.negated:
                    continue
                w = REL_WEIGHT.get(rel.type, 0.4) * 0.45 * act.get(cid, 0.0) / (1 + depth)
                if w < 0.08:
                    continue
                edge_key = f"rev:{rel.relation_id}"
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                subj = self._label(rel.subject_id)
                fired.append(FiredEdge(subj, rel.type, self._label(cid), w, depth + 1))
                bleed = act.get(cid, 0.0) * 0.4
                if bleed > act.get(rel.subject_id, 0.0):
                    act[rel.subject_id] = bleed
                    if depth + 1 < self.hop_budget:
                        queue.append((rel.subject_id, depth + 1))

        fired.sort(key=lambda e: -e.weight)
        # de-dupe lines keep strongest
        uniq: list[FiredEdge] = []
        seen_line: set[str] = set()
        for e in fired:
            line = e.line()
            if line in seen_line:
                continue
            seen_line.add(line)
            uniq.append(e)
        result.fired = uniq[:24]
        result.activation = {self._label(k): v for k, v in act.items()}

        if result.strength() < 0.35:
            result.unknown = True
            focus = terms[0] if terms else query
            result.gap = f"weak fire for {focus!r} — related structure missing"
            result.pursuit = self._pursue(focus, result)
            self.open_gaps[focus.casefold()] = {
                "gap": result.gap,
                "query": query,
                "terms": terms,
                "status": "open",
                "partial": [e.line() for e in result.fired[:6]],
            }
        else:
            # closing gaps if this query settled one
            for t in terms:
                g = self.open_gaps.get(t.casefold())
                if g and g.get("status") == "open":
                    g["status"] = "closing"
                    g["settled_by"] = [e.line() for e in result.fired[:4]]
        return result

    def _pursue(self, focus: str, result: ActivationResult) -> list[str]:
        pursuits = []
        if result.fired:
            pursuits.append(
                "partial fire: " + "; ".join(e.line() for e in result.fired[:4])
            )
        pursuits.append(f"ask what kind of thing {focus} is")
        pursuits.append(f"ask what {focus} causes, requires, or is used for")
        pursuits.append(f"ask what {focus} means in one sentence")
        # neighbors that might complete the picture
        top = sorted(result.activation.items(), key=lambda kv: -kv[1])[:5]
        if top:
            pursuits.append(
                "nearby lit: " + ", ".join(f"{n}({v:.2f})" for n, v in top)
            )
        return pursuits

    def notice_teach(self, subject: str, relation: str, obj: str) -> list[str]:
        """When something is taught, close matching open gaps."""
        closed = []
        key = subject.casefold()
        g = self.open_gaps.get(key)
        if g and g.get("status") in {"open", "closing"}:
            g["status"] = "closed"
            g["closed_by"] = f"{subject} {relation} {obj}"
            closed.append(key)
        # also close if object was the gap term
        ok = obj.casefold()
        g2 = self.open_gaps.get(ok)
        if g2 and g2.get("status") in {"open", "closing"}:
            g2["status"] = "closed"
            g2["closed_by"] = f"{subject} {relation} {obj}"
            closed.append(ok)
        return closed

    def open_gap_lines(self, limit: int = 8) -> list[str]:
        lines = []
        for key, g in list(self.open_gaps.items()):
            if g.get("status") != "open":
                continue
            lines.append(f"gap:{key} — {g.get('gap')}")
            if len(lines) >= limit:
                break
        return lines
