"""Cognon-as-unit fabric — every durable map unit is a GeneralCognon.

SNN spike cells are not units here. Concepts/gaps are not primary map kinds.
Relation experience mints Cognons; queries fire the Cognons that answered.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from .unit import GeneralCognon, Port


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def relation_edge_cognon_id(surface: str, a: str, b: str) -> str:
    return "Crel_" + _sha12(f"{surface.casefold()}|{a.casefold()}|{b.casefold()}")


def relation_kind_cognon_id(surface: str) -> str:
    return "Ckind_" + _sha12(surface.casefold())


def mint_relation_edge_cognon(
    *,
    surface: str,
    a: str,
    b: str,
    kind_id: str,
    evidence_id: str,
    transitive: bool = False,
) -> GeneralCognon:
    """One Cognon unit = one experienced relation edge (typed predictive fact)."""
    surface = surface.strip().casefold()
    a = a.strip().casefold()
    b = b.strip().casefold()
    cid = relation_edge_cognon_id(surface, a, b)
    # Expression: const True under bound (a,b). Evaluation uses applicability match.
    return GeneralCognon(
        id=cid,
        version=1,
        typed_inputs=[Port("subject", "symbol"), Port("object", "symbol")],
        typed_outputs=[Port("holds", "bool")],
        context_condition={},
        expression={"op": "const", "value": f"{a}|{surface}|{b}"},
        uncertainty_model="deterministic",
        supporting_evidence=[evidence_id],
        contradicting_evidence=[],
        dependencies=[relation_kind_cognon_id(surface)] if kind_id else [],
        applicability={
            "domain_id": f"relation_edge:{surface}:{a}:{b}",
            "surface": surface,
            "kind_id": kind_id,
            "subject": a,
            "object": b,
            "expr": f"{a} {surface} {b}",
            "role": "edge",
            "semantic_roles": {"subject": a, "object": b, "surface": surface},
        },
        usage_statistics={"success": 0, "fail": 0, "fire": 0},
        computation_cost=1.0,
        origin="learned_empirical",
        status="active",
        created_ms=int(time.time() * 1000),
    )


def mint_relation_kind_cognon(
    *,
    surface: str,
    kind_id: str,
    evidence_id: str,
    transitive: bool,
    supporting_chains: int = 0,
) -> GeneralCognon:
    """Kind Cognon: acquired relation type + induced properties (e.g. transitivity)."""
    surface = surface.strip().casefold()
    cid = relation_kind_cognon_id(surface)
    return GeneralCognon(
        id=cid,
        version=1,
        typed_inputs=[Port("a", "symbol"), Port("b", "symbol")],
        typed_outputs=[Port("related", "bool")],
        context_condition={},
        expression={"op": "const", "value": f"kind:{surface}:{'t' if transitive else 'n'}"},
        uncertainty_model="deterministic",
        supporting_evidence=[evidence_id],
        contradicting_evidence=[],
        dependencies=[],
        applicability={
            "domain_id": f"relation_kind:{surface}",
            "surface": surface,
            "kind_id": kind_id,
            "transitive": bool(transitive),
            "supporting_chains": int(supporting_chains),
            "expr": f"kind:{surface}" + ("·transitive" if transitive else ""),
            "role": "kind",
            "was_preprogrammed_type": False,
        },
        usage_statistics={"success": 0, "fail": 0, "fire": 0},
        computation_cost=1.0,
        origin="learned_empirical",
        status="active",
        created_ms=int(time.time() * 1000),
    )


def mint_hypothesis_cognon(*, label: str, evidence_id: str = "gap") -> GeneralCognon:
    """Unknown becomes a hypothesis Cognon slot — not a decorative gap hole."""
    lab = label.strip().casefold() or "unknown"
    cid = "Chyp_" + _sha12(lab)
    return GeneralCognon(
        id=cid,
        version=1,
        typed_inputs=[Port("query", "symbol")],
        typed_outputs=[Port("meaning", "symbol")],
        context_condition={},
        expression={"op": "const", "value": None},
        uncertainty_model="unresolved",
        supporting_evidence=[evidence_id],
        contradicting_evidence=[],
        dependencies=[],
        applicability={
            "domain_id": "hypothesis",
            "label": lab,
            "expr": f"?{lab}",
            "role": "hypothesis",
        },
        usage_statistics={"success": 0, "fail": 0, "fire": 0},
        computation_cost=1.0,
        origin="unverified_hypothesis",
        status="hypothesis",
        created_ms=int(time.time() * 1000),
    )


def retire_hypothesis_cognons(mind: Any, labels: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Close gap Cognons when settling structure is taught."""
    retired: list[str] = []
    wanted = {str(x).strip().casefold() for x in (labels or []) if str(x).strip()}
    if mind is None or not wanted:
        return retired
    for cid, c in list(getattr(mind, "cognons", {}) or {}).items():
        app = getattr(c, "applicability", None) or {}
        if app.get("role") != "hypothesis":
            continue
        lab = str(app.get("label") or "").casefold()
        if lab not in wanted:
            continue
        c.status = "retired"
        app = dict(app)
        app["closed"] = True
        c.applicability = app
        retired.append(cid)
    return retired


def register_relation_experience(
    mind: Any,
    *,
    surface: str,
    a: str,
    b: str,
    kind_id: str,
    evidence_id: str,
    transitive: bool = False,
    supporting_chains: int = 0,
) -> dict[str, Any]:
    """Mint/revise kind + edge Cognons; return ids that should light on the map."""
    kind_c = mint_relation_kind_cognon(
        surface=surface,
        kind_id=kind_id,
        evidence_id=evidence_id,
        transitive=transitive,
        supporting_chains=supporting_chains,
    )
    # Update kind Cognon in place if already present with new transitivity.
    existing = mind.cognons.get(kind_c.id)
    if existing is not None:
        existing.applicability["transitive"] = bool(transitive)
        existing.applicability["supporting_chains"] = int(supporting_chains)
        existing.applicability["expr"] = (
            f"kind:{surface.casefold()}" + ("·transitive" if transitive else "")
        )
        existing.expression = {"op": "const", "value": f"kind:{surface.casefold()}:{'t' if transitive else 'n'}"}
        if evidence_id not in existing.supporting_evidence:
            existing.supporting_evidence.append(evidence_id)
        existing.version += 1
        mind._persist_cognon(existing)
        kind_out = existing
    else:
        kind_out = mind.register_cognon(kind_c, consolidate=False)

    edge_c = mint_relation_edge_cognon(
        surface=surface,
        a=a,
        b=b,
        kind_id=kind_id,
        evidence_id=evidence_id,
        transitive=transitive,
    )
    edge_out = mind.register_cognon(edge_c, consolidate=False)
    _bump_fire(edge_out)
    _bump_fire(kind_out)
    mind._persist_cognon(edge_out)
    mind._persist_cognon(kind_out)
    return {
        "kind_cognon_id": kind_out.id,
        "edge_cognon_id": edge_out.id,
        "fired": [edge_out.id, kind_out.id],
    }


def _edge_cognons(mind: Any, surface: str) -> list[GeneralCognon]:
    surface = surface.casefold()
    out = []
    for c in mind.cognons.values():
        if c.status != "active":
            continue
        app = c.applicability or {}
        if app.get("role") == "edge" and str(app.get("surface") or "").casefold() == surface:
            out.append(c)
    return out


def evaluate_edge_cognon(c: GeneralCognon, a: str, b: str) -> bool:
    """Causal hold check: this Cognon unit asserts (a surface b) iff bindings match."""
    if c.status != "active":
        return False
    app = c.applicability or {}
    if app.get("role") != "edge":
        return False
    return (
        str(app.get("subject") or "").casefold() == a.casefold()
        and str(app.get("object") or "").casefold() == b.casefold()
    )


def reason_relation(
    mind: Any,
    *,
    surface: str,
    a: str,
    b: str,
    allow_transitivity: bool = True,
) -> dict[str, Any]:
    """Answer from Cognon population only — not ConceptStore paint.

    Direct: an edge Cognon evaluates true for (a,b).
    Transfer: kind Cognon has induced transitive=True and a path exists through edge Cognons.
    Ablation: no matching Cognons → unknown (even if a side store has facts).
    """
    surface = (surface or "").strip().casefold()
    a = (a or "").strip().casefold()
    b = (b or "").strip().casefold()
    if not surface or not a or not b:
        return {"status": "unknown", "rules": [], "fired": [], "path": [], "reason": "bad_query"}

    kind = mind.cognons.get(relation_kind_cognon_id(surface))
    edges = _edge_cognons(mind, surface)
    if kind is None and not edges:
        return {
            "status": "unknown",
            "rules": ["cognon_units"],
            "fired": [],
            "path": [],
            "reason": "no_cognons_for_surface",
        }

    # Direct edge Cognon
    for e in edges:
        if evaluate_edge_cognon(e, a, b):
            fired = [e.id]
            if kind is not None:
                fired.append(kind.id)
            for cid in fired:
                c = mind.cognons.get(cid)
                if c:
                    _bump_fire(c)
                    mind._persist_cognon(c)
            return {
                "status": "yes",
                "rules": ["cognon_units", "edge_cognon_eval", "direct_fact"],
                "fired": fired,
                "path": [e.id],
                "kind_cognon_id": kind.id if kind else None,
                "transitive": bool((kind.applicability or {}).get("transitive")) if kind else False,
                "reason": "edge_cognon",
            }

    transitive = bool(allow_transitivity and kind and (kind.applicability or {}).get("transitive"))
    if not transitive:
        fired = [kind.id] if kind is not None else []
        for cid in fired:
            c = mind.cognons.get(cid)
            if c:
                _bump_fire(c)
                mind._persist_cognon(c)
        return {
            "status": "unknown",
            "rules": ["cognon_units", "kind_cognon"] + (["not_transitive"] if kind else []),
            "fired": fired,
            "path": [],
            "kind_cognon_id": kind.id if kind else None,
            "transitive": False,
            "reason": "no_direct_edge_cognon",
        }

    # BFS over edge Cognons (computational fabric), authorized by kind Cognon.
    forward: dict[str, list[tuple[str, str]]] = {}  # node -> [(next, edge_cognon_id)]
    for e in edges:
        app = e.applicability or {}
        s = str(app.get("subject") or "").casefold()
        t = str(app.get("object") or "").casefold()
        if s and t and s != t:
            forward.setdefault(s, []).append((t, e.id))

    prev: dict[str, tuple[str, str]] = {}
    seen = {a}
    queue = [a]
    found = False
    while queue:
        cur = queue.pop(0)
        for nxt, eid in forward.get(cur, []):
            if nxt in seen:
                continue
            prev[nxt] = (cur, eid)
            if nxt == b:
                found = True
                queue.clear()
                break
            seen.add(nxt)
            queue.append(nxt)
            if len(seen) > 512:
                queue.clear()
                break

    if not found:
        _bump_fire(kind)
        mind._persist_cognon(kind)
        return {
            "status": "unknown",
            "rules": ["cognon_units", "kind_cognon", "acquired_transitivity"],
            "fired": [kind.id],
            "path": [],
            "kind_cognon_id": kind.id,
            "transitive": True,
            "reason": "no_path_in_cognon_fabric",
        }

    # Reconstruct path of edge Cognon ids
    path_ids: list[str] = []
    node = b
    while node != a:
        parent, eid = prev[node]
        path_ids.append(eid)
        node = parent
    path_ids.reverse()
    fired = [kind.id] + path_ids
    for cid in fired:
        c = mind.cognons.get(cid)
        if c:
            _bump_fire(c)
            mind._persist_cognon(c)
    return {
        "status": "yes",
        "rules": [
            "cognon_units",
            "kind_cognon",
            "acquired_transitivity",
            "typed_relation_path",
            "cognon_path_eval",
        ],
        "fired": fired,
        "path": path_ids,
        "kind_cognon_id": kind.id,
        "transitive": True,
        "reason": "cognon_transitive_path",
    }


def fire_relation_query(
    mind: Any,
    *,
    surface: str,
    a: str,
    b: str,
    status: str = "",
    via_transitivity: bool = False,
    allow_transitivity: bool = True,
) -> list[str]:
    """Back-compat: prefer causal reason_relation; return fired Cognon ids."""
    result = reason_relation(
        mind, surface=surface, a=a, b=b, allow_transitivity=allow_transitivity
    )
    return list(result.get("fired") or [])


def _bump_fire(c: GeneralCognon) -> None:
    stats = dict(c.usage_statistics or {})
    stats["fire"] = int(stats.get("fire") or 0) + 1
    stats["success"] = int(stats.get("success") or 0) + 1
    c.usage_statistics = stats


def build_cognon_only_graph(
    mind: Any,
    *,
    last_fired: list[str] | None = None,
    max_nodes: int = 120,
) -> dict[str, Any]:
    """Map contract: every node is a Cognon. Fire = used this turn / recent use."""
    fired_set = {str(x) for x in (last_fired or [])}
    cognons = [c for c in mind.cognons.values() if c.status in {"active", "hypothesis"}]
    # Prefer recently fired, then edge/kind roles, then newest.
    def score(c: GeneralCognon) -> tuple:
        app = c.applicability or {}
        role = str(app.get("role") or "")
        fire_n = int((c.usage_statistics or {}).get("fire") or 0)
        return (
            0 if c.id in fired_set else 1,
            0 if role in {"edge", "kind", "hypothesis"} else 1,
            -fire_n,
            -int(c.created_ms or 0),
        )

    cognons = sorted(cognons, key=score)[:max_nodes]
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    ids = {c.id for c in cognons}
    for c in cognons:
        app = c.applicability or {}
        expr = str(app.get("expr") or "")
        if not expr:
            try:
                from .cognon import ast_to_string

                expr = ast_to_string(c.expression)
            except Exception:
                expr = c.id
        fire = 1.0 if c.id in fired_set else min(
            1.0, 0.15 + 0.08 * float((c.usage_statistics or {}).get("fire") or 0)
        )
        role = str(app.get("role") or "cognon")
        nodes.append(
            {
                "id": c.id,
                "kind": "cognon",
                "label": (expr or c.id)[:40],
                "expr": expr,
                "origin": c.origin,
                "status": c.status,
                "role": role,
                "activity": min(1.0, 0.35 + fire * 0.65),
                "fire": round(fire, 4),
                "unknown": c.status == "hypothesis",
                "inputs": [f"{p.name}:{p.type}" for p in (c.typed_inputs or [])],
                "outputs": [f"{p.name}:{p.type}" for p in (c.typed_outputs or [])],
                "dependencies": list(c.dependencies or []),
                "usage": dict(c.usage_statistics or {}),
            }
        )
        for dep in c.dependencies or []:
            if dep in ids:
                edges.append({"source": str(dep), "target": c.id, "type": "USES"})
        # Edge Cognons link subject→object via kind surface as typed edge label.
        if role == "edge":
            # Connect kind → edge
            kid = relation_kind_cognon_id(str(app.get("surface") or ""))
            if kid in ids and kid != c.id:
                if not any(e["source"] == kid and e["target"] == c.id for e in edges):
                    edges.append(
                        {
                            "source": kid,
                            "target": c.id,
                            "type": str(app.get("surface") or "REL"),
                        }
                    )
    return {
        "nodes": nodes,
        "edges": edges,
        "layout": "cognon_units",
        "firing_now": sorted(fired_set),
    }
