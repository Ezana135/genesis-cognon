"""Bounded numeric program search and explicit acquired-operator reuse.

The supplied grammar is deliberately finite. A fit is a hypothesis within this
search space, not a discovered universal law. Enumeration and evaluation share
one wall-clock/candidate budget; incorrect or unevaluable fits are never exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Any, Iterator, Sequence
import json
import heapq
import math
import re
import time

from .cognon import canonicalize_ast, eval_ast, ast_to_string

MAX_DEPTH = 5
MAX_CANDIDATES = 10_000
MAX_SECONDS = 10.0


@dataclass
class LibraryEntry:
    id: str
    params: list[str]
    ast: dict
    arity: int
    description_cost: float
    success: int = 0
    fail: int = 0
    origin: str = "abstraction"
    source_ids: list[str] = field(default_factory=list)
    param_types: list[str] = field(default_factory=list)
    output_type: str = "rational"


@dataclass
class Candidate:
    ast: dict
    depth: int
    desc_cost: float
    uses_library: tuple[str, ...] = ()
    score: float | None = None
    residual: float | None = None
    nll: float | None = None


def numeric(value: Any) -> Fraction:
    """Treat JSON decimals as decimals; retain exact rational strings."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite numeric evidence")
        value = str(value)
    if isinstance(value, str):
        value = value.strip()
        if len(value) > 4096 or "_" in value:
            raise ValueError("numeric representation exceeds precision budget")
        # Fraction expands decimal exponents while parsing, before a bit-length
        # check can run. Reject compact enormous exponents before allocation.
        exponent = re.search(r"[eE]([+-]?\d+)\s*$", value)
        if exponent:
            digits = exponent.group(1).lstrip("+-").lstrip("0")
            if len(digits) > 4 or (digits and int(digits) > 4096):
                raise ValueError("numeric exponent exceeds precision budget")
    try:
        out = Fraction(value)
    except ZeroDivisionError:
        raise ValueError("numeric denominator must be nonzero") from None
    if out.numerator.bit_length() + out.denominator.bit_length() > 4096:
        raise ValueError("numeric evidence exceeds precision budget")
    return out


def _const(value: Any) -> dict:
    q = numeric(value)
    return {"op": "CONSTANT", "value": int(q) if q.denominator == 1 else str(q)}


def _var(name: str) -> dict:
    return {"op": "VARIABLE", "name": name}


def _key(ast: dict) -> str:
    return json.dumps(ast, sort_keys=True, separators=(",", ":"))


def description_cost(ast: dict) -> float:
    """Declared structural/constant encoding proxy; identifiers do not earn cost."""
    op = ast.get("op")
    if op == "CONSTANT":
        try:
            q = numeric(ast["value"])
            return 1.0 + math.log2(abs(q.numerator) + 1) + math.log2(q.denominator)
        except (ValueError, TypeError, OverflowError):
            return 1.0 + len(str(ast.get("value", "")))
    return 1.0 + sum(description_cost(a) for a in ast.get("args", []))


def normalize_numeric_ast(ast: dict) -> dict:
    node = {k: v for k, v in ast.items() if k != "args"}
    if node.get("op") == "CONSTANT":
        try: node = _const(node["value"])
        except (ValueError, TypeError, OverflowError): pass
    if "args" in ast: node["args"] = [normalize_numeric_ast(a) for a in ast["args"]]
    return canonicalize_ast(node)


def simplify(ast: dict) -> dict:
    """Only exact arithmetic identities; no training-output based deduplication."""
    node = canonicalize_ast(ast)
    op, args = node.get("op"), node.get("args", [])
    if op == "CONSTANT":
        try:
            return _const(node["value"])
        except (TypeError, ValueError, OverflowError):
            return node
    if op in {"ADD", "SUBTRACT", "MULTIPLY", "DIVIDE"} and args:
        if all(a.get("op") == "CONSTANT" for a in args):
            try:
                value = numeric(eval_ast(node, {}, budget=[100]))
                if value.numerator.bit_length() + value.denominator.bit_length() < 64:
                    return _const(value)
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                pass
        if len(args) == 2:
            a, b = args
            zero, one = _const(0), _const(1)
            if op == "ADD":
                if a == zero: return b
                if b == zero: return a
            if op == "MULTIPLY":
                if a == zero or b == zero: return zero
                if a == one: return b
                if b == one: return a
            if op == "SUBTRACT":
                if a == b: return zero
                if b == zero: return a
            if op == "DIVIDE" and b == one:
                return a
    return node


def _ranked_library(library: Sequence[LibraryEntry]) -> list[LibraryEntry]:
    # A bounded search prefix; failed operators are demoted, not counted as facts.
    unique = {}
    for entry in library:
        if entry.arity != len(entry.params) or not 1 <= entry.arity <= 3:
            continue
        if entry.param_types and any(t not in {"int", "rational", "bool", "any"} for t in entry.param_types):
            continue
        if entry.output_type not in {"int", "rational", "bool", "any"}:
            continue
        unique.setdefault(_key(entry.ast) + repr(entry.params), entry)
    return sorted(unique.values(), key=lambda e: (-(e.success - e.fail), e.description_cost, _key(e.ast), tuple(e.params)))[:16]


def _iter_candidates(
    var_names: Sequence[str], library: Sequence[LibraryEntry], *, constants: Sequence,
    max_depth: int, max_candidates: int, deadline: float, allow_library: bool, meta: dict,
) -> Iterator[Candidate]:
    seen: set[str] = set()
    levels: list[list[Candidate]] = []
    ranked = _ranked_library(library) if allow_library else []

    def limited() -> bool:
        if time.perf_counter() >= deadline:
            meta.update(limited=True, limit_reason="time_budget")
            return True
        if meta["count"] >= max_candidates:
            meta.update(limited=True, limit_reason="candidate_budget")
            return True
        return False

    def make(ast: dict, depth: int, uses: tuple = ()) -> Candidate | None:
        if limited(): return None
        node = simplify(ast)
        # New numeric literals are supplied from evidence/solver proposals.
        # Do not fill the search frontier with arbitrary constant arithmetic.
        if depth > 0 and node.get("op") == "CONSTANT": return None
        key = _key(node)
        if key in seen: return None
        seen.add(key)
        meta["count"] += 1
        return Candidate(node, depth, description_cost(node), tuple(sorted(set(uses))))

    atoms = []
    for ast in [_var(v) for v in var_names] + [_const(c) for c in constants]:
        c = make(ast, 0)
        if c is not None:
            atoms.append(c)
            yield c
        if limited(): return
    levels.append(atoms)

    for depth in range(1, max_depth + 1):
        if limited(): return
        meta["max_depth_reached"] = depth
        base = [c for level in levels for c in level]
        prev = levels[-1]
        current = []
        # Interleave reusable calls and primitive arithmetic. Multi-argument
        # operators use bounded cost-ordered tuples, never an unbounded product.
        for entry in ranked:
            arg_bank = sorted(base, key=lambda c: (c.desc_cost, c.depth, _key(c.ast)))[:24]
            tuples = product(arg_bank, repeat=entry.arity)
            for index, args in enumerate(tuples):
                if index >= 128: break
                if not args or max(a.depth for a in args) != depth - 1: continue
                node = {"op": "APPLY", "fn": entry.id, "args": [a.ast for a in args]}
                uses = (entry.id,) + tuple(u for a in args for u in a.uses_library)
                c = make(node, depth, uses)
                if c is not None:
                    current.append(c)
                    yield c
                if limited(): return
        ordered_prev = sorted(prev, key=lambda c: (c.desc_cost, _key(c.ast)))
        ordered_base = sorted(base, key=lambda c: (c.desc_cost, _key(c.ast)))
        # Merge sorted rows lazily: expensive pairs cannot exhaust the budget
        # before cheap combinations later in an arbitrary insertion order.
        pairs = [(a.desc_cost + ordered_base[0].desc_cost, i, 0)
                 for i, a in enumerate(ordered_prev)] if ordered_base else []
        heapq.heapify(pairs)
        while pairs:
            if limited(): return
            _, i, j = heapq.heappop(pairs)
            a, b = ordered_prev[i], ordered_base[j]
            if j + 1 < len(ordered_base):
                heapq.heappush(pairs, (a.desc_cost + ordered_base[j+1].desc_cost, i, j+1))
            for op in ("ADD", "SUBTRACT", "MULTIPLY", "DIVIDE"):
                for left, right in ((a, b), (b, a)) if op in {"SUBTRACT", "DIVIDE"} and a is not b else ((a, b),):
                    c = make({"op": op, "args": [left.ast, right.ast]}, depth, left.uses_library + right.uses_library)
                    if c is not None:
                        current.append(c)
                        yield c
                    if limited(): return
        if not current: return
        levels.append(current)


def enumerate_with_library(
    var_names: Sequence[str], library: Sequence[LibraryEntry] | None = None, *,
    constants: Sequence = (0, 1, 2, 3), max_depth: int = MAX_DEPTH,
    max_candidates: int = MAX_CANDIDATES, max_seconds: float = MAX_SECONDS,
    allow_library: bool = True,
) -> tuple[list[Candidate], dict[str, Any]]:
    started = time.perf_counter()
    meta = {"count": 0, "limited": False, "limit_reason": None, "max_depth_reached": 0,
            "library_size": len(library or []), "allow_library": allow_library}
    candidates = list(_iter_candidates(var_names, list(library or []), constants=constants,
        max_depth=max_depth, max_candidates=max_candidates,
        deadline=started + max(0.0, max_seconds), allow_library=allow_library, meta=meta))
    meta["elapsed"] = time.perf_counter() - started
    return candidates, meta


def _fit(candidate: Candidate, observations, library_env, deadline: float | None = None) -> bool:
    residual = 0.0
    for env, y in observations:
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("prediction scoring deadline")
        try:
            prediction = numeric(eval_ast(candidate.ast, {**library_env, **env}, budget=[4096]))
            truth = numeric(y)
            if prediction != truth:
                residual += 1.0 + min(abs(float(prediction - truth)), 1e12)
        except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError, RuntimeError):
            candidate.residual = float("inf")
            return False
    candidate.residual = residual
    candidate.nll = None  # residual is not a probabilistic likelihood
    candidate.score = residual + candidate.desc_cost + 0.01 * candidate.depth
    return residual == 0.0 and bool(observations)


def fit_observations(candidates, observations, *, library_env=None, compute_penalty=0.01, max_keep=40):
    """Exact mode: a low residual or failed evaluation never becomes a valid fit."""
    fits = []
    for candidate in candidates:
        if _fit(candidate, observations, library_env or {}):
            candidate.score = candidate.desc_cost + compute_penalty * candidate.depth
            fits.append(candidate)
    return sorted(fits, key=lambda c: (c.score, c.desc_cost, _key(c.ast)))[:max_keep]


def _affine_closed_form(observations, var_names) -> dict | None:
    if len(var_names) != 1 or len(observations) < 2: return None
    var = var_names[0]
    try:
        points = sorted(set((numeric(env[var]), numeric(y)) for env, y in observations))
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if len(points) < 2 or points[0][0] == points[1][0]: return None
    (x0, y0), (x1, y1) = points[:2]
    a = (y1-y0) / (x1-x0)
    b = y0-a*x0
    if any(a*x+b != y for x, y in points): return None
    mul = simplify({"op": "MULTIPLY", "args": [_const(a), _var(var)]})
    ast = simplify({"op": "ADD", "args": [mul, _const(b)]})
    return {"expression": ast_to_string(ast), "ast": ast, "score": description_cost(ast),
            "residual": 0.0, "uses_library": [], "origin": "supplied_affine_solver",
            "scope": "conditional_on_affine_family"}


def discover(observations, var_names, library=None, *, allow_library=True,
             max_seconds=MAX_SECONDS, allow_closed_form=True,
             max_candidates=MAX_CANDIDATES, max_depth=MAX_DEPTH) -> dict[str, Any]:
    started = time.perf_counter()
    deadline = started + max(0.0, float(max_seconds))
    if not 1 <= len(var_names) <= 16 or len(set(var_names)) != len(var_names):
        raise ValueError("need 1..16 distinct variable names")
    if not 0 <= max_depth <= 8 or not 1 <= max_candidates <= 100_000:
        raise ValueError("search budget outside supported bounds")
    if not observations or len(observations) > 512:
        return {"best": None, "fits": [], "candidates_evaluated": 0,
                "meta": {"reason": "need_1_to_512_observations", "elapsed": 0.0}}
    obs = []
    inputs = {}
    try:
        for env, y in observations:
            converted = {v: numeric(env[v]) for v in var_names}
            target = numeric(y)
            key = tuple(converted[v] for v in var_names)
            if key in inputs and inputs[key] != target:
                return {"best": None, "fits": [], "candidates_evaluated": 0,
                        "meta": {"reason": "contradictory_observations", "elapsed": time.perf_counter()-started}}
            inputs[key] = target
            obs.append((converted, target))
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"best": None, "fits": [], "candidates_evaluated": 0,
                "meta": {"reason": "unsupported_numeric_evidence", "elapsed": time.perf_counter()-started}}
    lib = list(library or [])
    lib_env = {e.id: {"ast": e.ast, "params": e.params} for e in lib}
    if time.perf_counter() >= deadline:
        return {"best": None, "fits": [], "candidates_evaluated": 0,
                "meta": {"limited": True, "limit_reason": "time_budget", "elapsed": time.perf_counter()-started}}
    if allow_closed_form:
        closed = _affine_closed_form(obs, var_names)
        if closed:
            checked = 1
            # Compile reusable structure into the solution where it exactly
            # matches. The algebraic solver is still explicitly a supplied tool.
            if allow_library:
                from .abstract_lib import rewrite_with_abstraction
                for entry in _ranked_library(lib):
                    if time.perf_counter() >= deadline or checked >= max_candidates: break
                    rewritten = rewrite_with_abstraction(closed["ast"], entry)
                    if rewritten is not None and description_cost(rewritten) < description_cost(closed["ast"]):
                        candidate = Candidate(rewritten, 1, description_cost(rewritten), (entry.id,))
                        checked += 1
                        try:
                            exact = _fit(candidate, obs, lib_env, deadline)
                        except TimeoutError:
                            break
                        if exact:
                            closed.update(ast=rewritten, expression=ast_to_string(rewritten),
                                          uses_library=list(set(closed["uses_library"] + [entry.id])))
            closed["score"] = description_cost(closed["ast"])
            return {"meta": {"path": "affine_closed_form", "count": checked,
                             "elapsed": time.perf_counter()-started,
                             "scope": "affine_family_only", "search_exhaustive": False},
                    "fits": [closed], "best": closed, "candidates_evaluated": checked}
    constants = [Fraction(c) for c in (0, 1, 2, 3)]
    for env, y in obs:
        for q in [y, *env.values(), *(y - env[v] for v in var_names)]:
            if abs(q) <= 32 and q not in constants and len(constants) < 16:
                constants.append(q)
    meta = {"count": 0, "limited": False, "limit_reason": None, "max_depth_reached": 0,
            "library_size": len(lib), "allow_library": allow_library,
            "search_exhaustive": False, "scope": "bounded_numeric_grammar"}
    fits = []
    evaluated = 0
    first_exact_at = None
    for candidate in _iter_candidates(var_names, lib, constants=constants,
            max_depth=max_depth, max_candidates=max_candidates, deadline=deadline,
            allow_library=allow_library, meta=meta):
        try:
            exact = _fit(candidate, obs, lib_env, deadline)
        except TimeoutError:
            meta.update(limited=True, limit_reason="time_budget")
            break
        evaluated += 1
        if exact:
            if first_exact_at is None: first_exact_at = evaluated
            fits.append(candidate)
    fits.sort(key=lambda c: (c.score, c.desc_cost, _key(c.ast)))
    # Keep alternatives; do not claim all possible programs were considered.
    packed = [{"expression": ast_to_string(c.ast), "ast": c.ast, "score": c.score,
               "residual": c.residual, "desc_cost": c.desc_cost,
               "uses_library": list(c.uses_library), "depth": c.depth} for c in fits[:12]]
    meta.update(elapsed=time.perf_counter()-started, exact_fits_found=len(fits), first_exact_at=first_exact_at)
    return {"meta": meta, "fits": packed, "best": packed[0] if packed else None,
            "candidates_evaluated": evaluated}
