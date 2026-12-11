"""Structural library learning from distinct acquired numeric programs.

Definitions use stable content IDs. Proposals must reconstruct their supporting
programs exactly and reduce a declared encoding cost, including call arguments
and the new definition. Repeated inserts of one function are not new tasks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import copy
import hashlib
import json
import time

from .cognon import canonicalize_ast
from .expr_search import LibraryEntry, description_cost, normalize_numeric_ast


@dataclass
class AbstractionProposal:
    entry: LibraryEntry
    original_cost: float
    shared_cost: float
    benefit: float
    supporting_asts: list[dict]
    verified: bool


def _key(ast: dict) -> str:
    return json.dumps(normalize_numeric_ast(ast), sort_keys=True, separators=(",", ":"))


def _nodes(ast: dict) -> int:
    return 1 + sum(_nodes(a) for a in ast.get("args", []))


def _variables(ast: dict) -> list[str]:
    names = []
    def walk(node):
        if node.get("op") == "VARIABLE" and node["name"] not in names:
            names.append(node["name"])
        for child in node.get("args", []): walk(child)
    walk(ast)
    return names


def _substitute(ast: dict, bindings: dict[str, dict]) -> dict:
    if ast.get("op") == "VARIABLE" and ast["name"] in bindings:
        return copy.deepcopy(bindings[ast["name"]])
    out = {k: copy.deepcopy(v) for k, v in ast.items() if k != "args"}
    if "args" in ast:
        out["args"] = [_substitute(a, bindings) for a in ast["args"]]
    return canonicalize_ast(out)


def normalized_template(ast: dict) -> tuple[dict, list[str]]:
    names = _variables(ast)
    params = [f"p{i}" for i in range(len(names))]
    body = _substitute(ast, {name: {"op": "VARIABLE", "name": p} for name, p in zip(names, params)})
    return body, params


def stable_entry_id(ast: dict, params: Sequence[str]) -> str:
    # Normalize bound parameter names; free variables are rejected elsewhere.
    body = _substitute(ast, {name: {"op": "VARIABLE", "name": f"p{i}"} for i, name in enumerate(params)})
    payload = json.dumps({"body": normalize_numeric_ast(body), "arity": len(params), "type": "rational"}, sort_keys=True)
    return "Abs_" + hashlib.sha256(payload.encode()).hexdigest()[:16]


def _match(pattern: dict, node: dict, params: set[str], bindings: dict) -> bool:
    if pattern.get("op") == "VARIABLE" and pattern.get("name") in params:
        name = pattern["name"]
        if name in bindings:
            return _key(bindings[name]) == _key(node)
        bindings[name] = node
        return True
    if pattern.get("op") != node.get("op"):
        return False
    for k, v in pattern.items():
        if k != "args" and node.get(k) != v:
            return False
    pa, na = pattern.get("args", []), node.get("args", [])
    if len(pa) != len(na): return False
    snapshot = dict(bindings)
    if all(_match(a, b, params, bindings) for a, b in zip(pa, na)):
        return True
    bindings.clear(); bindings.update(snapshot)
    # Parameters and constants can reorder a commutative pattern on substitution.
    if len(pa) == 2 and pattern.get("op") in {"ADD", "MULTIPLY", "AND", "OR", "XOR"}:
        if all(_match(a, b, params, bindings) for a, b in zip(pa, reversed(na))):
            return True
    bindings.clear(); bindings.update(snapshot)
    return False


def expand_library_calls(ast: dict, library: dict[str, Any], *, max_nodes: int = 10_000) -> dict:
    """Inline executable definitions for an intact, usable primitive baseline."""
    budget = [max_nodes]
    def expand(node, stack=()):
        budget[0] -= 1
        if budget[0] < 0: raise ValueError("library expansion budget exhausted")
        if node.get("op") == "APPLY":
            fid = node.get("fn")
            if fid in stack: raise ValueError("recursive library definition")
            if fid not in library: raise ValueError(f"missing library definition: {fid}")
            entry = library[fid]
            body = entry.ast if isinstance(entry, LibraryEntry) else entry["ast"]
            params = entry.params if isinstance(entry, LibraryEntry) else entry.get("params", [])
            args = node.get("args", [])
            if len(params) != len(args): raise ValueError("library arity mismatch")
            bound = {p: expand(a, stack) for p, a in zip(params, args)}
            return expand(_substitute(body, bound), (*stack, fid))
        out = {k: copy.deepcopy(v) for k, v in node.items() if k != "args"}
        if "args" in node:
            out["args"] = [expand(a, stack) for a in node["args"]]
        return canonicalize_ast(out)
    return expand(ast)


def rewrite_with_abstraction(ast: dict, entry: LibraryEntry) -> dict | None:
    """Replace nonoverlapping structural instances, checking repeated bindings."""
    if entry.arity != len(entry.params) or not entry.params:
        return None
    changed = False
    def rewrite(node):
        nonlocal changed
        bindings = {}
        if node.get("op") != "VARIABLE" and _match(entry.ast, node, set(entry.params), bindings):
            if all(p in bindings for p in entry.params):
                changed = True
                return {"op": "APPLY", "fn": entry.id,
                        "args": [copy.deepcopy(bindings[p]) for p in entry.params]}
        out = {k: copy.deepcopy(v) for k, v in node.items() if k != "args"}
        if "args" in node: out["args"] = [rewrite(a) for a in node["args"]]
        return out
    result = canonicalize_ast(rewrite(canonicalize_ast(ast)))
    return result if changed else None


def anti_unify(left: dict, right: dict) -> tuple[dict, list[str]]:
    """Least structural generalization; equal mismatch pairs share a parameter."""
    pairs: dict[tuple[str, str], str] = {}
    def generalize(a, b):
        if _key(a) == _key(b): return copy.deepcopy(a)
        header_a = {k: v for k, v in a.items() if k != "args"}
        header_b = {k: v for k, v in b.items() if k != "args"}
        aa, ba = a.get("args", []), b.get("args", [])
        if header_a == header_b and len(aa) == len(ba) and aa:
            return {**copy.deepcopy(header_a), "args": [generalize(x, y) for x, y in zip(aa, ba)]}
        key = (_key(a), _key(b))
        param = pairs.setdefault(key, f"__generalized_{len(pairs)}")
        return {"op": "VARIABLE", "name": param}
    body = generalize(canonicalize_ast(left), canonicalize_ast(right))
    return normalized_template(body)


def extract_abstractions(asts: Sequence[dict], *, max_seconds: float = 0.2,
                         max_proposals: int = 8) -> list[AbstractionProposal]:
    deadline = time.perf_counter() + max(0.0, max_seconds)
    distinct = list({_key(ast): canonicalize_ast(ast) for ast in asts}.values())[-128:]
    if len(distinct) < 2: return []
    patterns: dict[str, tuple[dict, list[str]]] = {}
    subtrees = []
    def collect(node):
        if node.get("op") not in {"VARIABLE", "CONSTANT", "REFERENCE", "APPLY"} and _nodes(node) >= 3:
            body, params = normalized_template(node)
            if 1 <= len(params) <= 3:
                patterns.setdefault(_key(body), (body, params))
                subtrees.append(node)
        for child in node.get("args", []): collect(child)
    for ast in distinct:
        if time.perf_counter() >= deadline: break
        collect(ast)
    # Bounded structural generalization beyond the old hard-coded affine case.
    unique_subtrees = list({_key(a): a for a in subtrees}.values())[:48]
    for i, a in enumerate(unique_subtrees):
        if time.perf_counter() >= deadline: break
        for b in unique_subtrees[i+1:]:
            if time.perf_counter() >= deadline: break
            if a.get("op") != b.get("op"): continue
            body, params = anti_unify(a, b)
            if body.get("op") != "VARIABLE" and 1 <= len(params) <= 3:
                patterns.setdefault(_key(body), (body, params))
    proposals = []
    for body, params in patterns.values():
        if time.perf_counter() >= deadline: break
        entry = LibraryEntry(id=stable_entry_id(body, params), params=params, ast=body,
                             arity=len(params), description_cost=description_cost(body)+2.0,
                             param_types=["rational"]*len(params))
        support, before, after = [], 0.0, entry.description_cost
        for ast in distinct:
            rewritten = rewrite_with_abstraction(ast, entry)
            if rewritten is None: continue
            # Exact reconstruction, not merely matching an engineered metric.
            if _key(expand_library_calls(rewritten, {entry.id: entry})) != _key(ast): continue
            support.append(ast)
            before += description_cost(ast)
            after += description_cost(rewritten)
        if len(support) >= 2 and before > after:
            proposals.append(AbstractionProposal(entry, before, after, before-after, support, True))
    proposals.sort(key=lambda p: (-p.benefit, p.entry.id))
    return proposals[:max_proposals]


def propose_affine_abstraction(asts: Sequence[dict]) -> AbstractionProposal | None:
    """Compatibility wrapper; structural mining no longer assumes affine form."""
    proposals = extract_abstractions(asts)
    return proposals[0] if proposals else None
