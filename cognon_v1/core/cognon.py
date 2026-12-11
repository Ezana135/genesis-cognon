"""Cognon schema, AST interpreter, and extraction from constraint bases."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any, Sequence
import hashlib
import json

from .algebra import BasisRow, unpack_bits
from .features import binary_feature_names
from .learner import HypothesisFamily, LearningKernel


SUPPORTED_NODES = {
    "CONSTANT",
    "VARIABLE",
    "XOR",
    "AND",
    "OR",
    "NOT",
    "ADD",
    "SUBTRACT",
    "MULTIPLY",
    "DIVIDE",
    "EQUAL",
    "COMPARE",
    "COND",
    "APPLY",
    "REFERENCE",
}


@dataclass
class Cognon:
    id: str
    version: int
    domain_id: str
    field: str
    model_degree: int
    input_schema: tuple
    feature_indices: tuple
    output_bindings: tuple
    function_ast: dict
    constraint_basis_id: str
    evidence_ids: tuple
    conflicting_evidence_ids: tuple
    parent_ids: tuple
    status: str
    usage_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Cognon":
        return cls(
            id=str(data["id"]),
            version=int(data["version"]),
            domain_id=str(data["domain_id"]),
            field=str(data["field"]),
            model_degree=int(data["model_degree"]),
            input_schema=tuple(data["input_schema"]),
            feature_indices=tuple(data.get("feature_indices") or ()),
            output_bindings=tuple(data["output_bindings"]),
            function_ast=dict(data["function_ast"]),
            constraint_basis_id=str(data.get("constraint_basis_id") or ""),
            evidence_ids=tuple(data.get("evidence_ids") or ()),
            conflicting_evidence_ids=tuple(data.get("conflicting_evidence_ids") or ()),
            parent_ids=tuple(data.get("parent_ids") or ()),
            status=str(data["status"]),
            usage_count=int(data.get("usage_count") or 0),
        )


def eval_ast(node: dict, env: dict[str, Any], *, budget: list[int] | None = None) -> Any:
    """Interpret a declarative AST. Never uses eval/exec."""
    if budget is None:
        budget = [10_000]
    budget[0] -= 1
    if budget[0] < 0:
        raise RuntimeError("AST evaluation budget exhausted")
    if not isinstance(node, dict):
        raise ValueError("AST nodes must be objects")
    op = node.get("op")
    if op not in SUPPORTED_NODES:
        raise ValueError(f"unsupported AST node: {op}")
    if op == "CONSTANT":
        v = node["value"]
        if isinstance(v, str) and "/" in v:
            return Fraction(v)
        return v
    if op == "VARIABLE":
        name = node["name"]
        if name not in env:
            raise KeyError(f"missing variable {name}")
        return env[name]
    if op == "REFERENCE":
        # resolved externally before eval, or stored under ref id in env
        rid = node["id"]
        if rid not in env:
            raise KeyError(f"missing reference {rid}")
        return env[rid]
    if op == "APPLY":
        # Library abstraction: {"op":"APPLY","fn":"F_id","args":[...]}
        # env[fn] may be a callable(args)->value or an AST template with params.
        fn = node.get("fn")
        arg_vals = [eval_ast(a, env, budget=budget) for a in node.get("args", [])]
        target = env.get(fn)
        if callable(target):
            return target(*arg_vals)
        if isinstance(target, dict) and "ast" in target:
            params = target.get("params") or []
            if len(params) != len(arg_vals) or len(set(params)) != len(params):
                raise ValueError(f"library function {fn} arity mismatch")
            # Function definitions are in scope, caller-local variable bindings
            # are not. Every captured value must be an explicit argument.
            local = {k: v for k, v in env.items() if callable(v) or (
                isinstance(v, dict) and "ast" in v and "params" in v
            )}
            for name, val in zip(params, arg_vals):
                local[name] = val
            return eval_ast(target["ast"], local, budget=budget)
        raise KeyError(f"missing library function {fn}")
    if op == "COND":
        children = node.get("args", [])
        if len(children) != 3:
            raise ValueError("COND needs 3 args")
        condition = eval_ast(children[0], env, budget=budget)
        # An unavailable or invalid unused branch must never be evaluated.
        return eval_ast(children[1] if int(condition) else children[2], env, budget=budget)
    args = [eval_ast(a, env, budget=budget) for a in node.get("args", [])]
    if op == "XOR":
        acc = 0
        for a in args:
            acc ^= int(a) & 1
        return acc
    if op == "AND":
        acc = 1
        for a in args:
            acc &= int(a) & 1
        return acc
    if op == "OR":
        acc = 0
        for a in args:
            acc |= int(a) & 1
        return acc
    if op == "NOT":
        if len(args) != 1:
            raise ValueError("NOT needs 1 arg")
        return (int(args[0]) & 1) ^ 1
    if op == "ADD":
        acc = Fraction(0)
        for a in args:
            acc += Fraction(a)
        return acc
    if op == "SUBTRACT":
        if len(args) != 2:
            raise ValueError("SUBTRACT needs 2 args")
        return Fraction(args[0]) - Fraction(args[1])
    if op == "MULTIPLY":
        acc = Fraction(1)
        for a in args:
            acc *= Fraction(a)
        return acc
    if op == "DIVIDE":
        if len(args) != 2:
            raise ValueError("DIVIDE needs 2 args")
        den = Fraction(args[1])
        if den == 0:
            raise ZeroDivisionError("DIVIDE by zero")
        return Fraction(args[0]) / den
    if op == "EQUAL":
        if len(args) != 2:
            raise ValueError("EQUAL needs 2 args")
        return int(Fraction(args[0]) == Fraction(args[1]))
    if op == "COMPARE":
        # returns -1, 0, 1
        if len(args) != 2:
            raise ValueError("COMPARE needs 2 args")
        a, b = Fraction(args[0]), Fraction(args[1])
        return -1 if a < b else (1 if a > b else 0)
    raise ValueError(f"unhandled op {op}")


def ast_to_string(node: dict) -> str:
    op = node.get("op")
    if op == "CONSTANT":
        return str(node["value"])
    if op == "VARIABLE":
        return str(node["name"])
    if op == "REFERENCE":
        return f"ref({node['id']})"
    if op == "APPLY":
        args = [ast_to_string(a) for a in node.get("args", [])]
        return f"{node.get('fn')}(" + ", ".join(args) + ")"
    args = [ast_to_string(a) for a in node.get("args", [])]
    if op in ("XOR", "AND", "OR", "ADD", "MULTIPLY"):
        if not args:
            return "0" if op in ("XOR", "ADD", "OR") else "1"
        joiner = {
            "XOR": " ⊕ ",
            "AND": " ∧ ",
            "OR": " ∨ ",
            "ADD": " + ",
            "MULTIPLY": " * ",
        }[op]
        return "(" + joiner.join(args) + ")"
    if op == "SUBTRACT":
        return f"({args[0]} - {args[1]})"
    if op == "DIVIDE":
        return f"({args[0]} / {args[1]})"
    if op == "EQUAL":
        return f"({args[0]} == {args[1]})"
    if op == "COMPARE":
        return f"cmp({args[0]}, {args[1]})"
    if op == "NOT":
        return f"¬({args[0]})"
    if op == "COND":
        return f"({args[0]} ? {args[1]} : {args[2]})"
    return json.dumps(node)


def canonicalize_ast(node: dict) -> dict:
    """Lightweight canonicalization for GF(2)/polynomial comparison."""
    op = node.get("op")
    if op in ("CONSTANT", "VARIABLE", "REFERENCE"):
        return dict(node)
    if op == "APPLY":
        return {
            "op": "APPLY",
            "fn": node.get("fn"),
            "args": [canonicalize_ast(a) for a in node.get("args", [])],
        }
    args = [canonicalize_ast(a) for a in node.get("args", [])]
    if op in ("XOR", "AND", "OR", "ADD", "MULTIPLY"):
        # sort by string form for determinism
        args = sorted(args, key=lambda a: json.dumps(a, sort_keys=True))
        # GF(2)/idempotent reductions for AND/XOR of identical literals
        if op in ("XOR", "AND"):
            uniq = []
            counts: dict[str, int] = {}
            for a in args:
                key = json.dumps(a, sort_keys=True)
                counts[key] = counts.get(key, 0) + 1
            seen = set()
            for a in args:
                key = json.dumps(a, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                c = counts[key]
                if op == "XOR" and c % 2 == 0:
                    continue
                uniq.append(a)
            args = uniq
            if not args:
                return {"op": "CONSTANT", "value": 1 if op == "AND" else 0}
            if len(args) == 1:
                return args[0]
        return {"op": op, "args": args}
    if op in ("SUBTRACT", "DIVIDE", "EQUAL", "COMPARE", "COND", "NOT"):
        return {"op": op, "args": args}
    return dict(node)


def function_hash(field: str, arity: int, ast: dict, output_semantics: str = "") -> str:
    payload = {
        "field": field,
        "arity": arity,
        "ast": canonicalize_ast(ast),
        "output_semantics": output_semantics,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _solve_gf2_coefficients(fam: HypothesisFamily, output_j: int) -> tuple[list[int | None], str]:
    """
    Back-substitute to recover coefficients for one output.
    Free variables provisionally set to 0 (candidate, not established).
    Returns list of length n_features with 0/1 or None if inconsistent.
    """
    n = fam.n_features
    if (fam.conflict_mask >> output_j) & 1:
        return [None] * n, "inconsistent"

    # Build system A w = b for this output from basis rows
    # Each row: feature_mask · w = output_bit_j
    # With free vars = 0, uniquely determined pivots give coefficients.
    coeffs = [0] * n
    determined = [False] * n
    # Process pivots high-to-low for back-substitution feel; GF(2) rows already reduced-ish
    for pivot in sorted(fam.basis.keys(), reverse=True):
        row: BasisRow = fam.basis[pivot]
        rhs = (row.output_mask >> output_j) & 1
        mask = row.feature_mask
        # account for already-set coefficients
        for i in range(n):
            if determined[i] and ((mask >> i) & 1):
                rhs ^= coeffs[i]
                mask &= ~(1 << i)
        # remaining bits in mask
        if mask == 0:
            if rhs != 0:
                return [None] * n, "inconsistent"
            continue
        # set free non-pivot bits to 0 (candidate)
        # keep only pivot bit if present, else lowest bit
        if (mask >> pivot) & 1:
            target = pivot
        else:
            target = (mask & -mask).bit_length() - 1
        for i in range(n):
            if i == target:
                continue
            if (mask >> i) & 1:
                # free -> 0
                determined[i] = True
                coeffs[i] = 0
                mask &= ~(1 << i)
        coeffs[target] = rhs
        determined[target] = True

    status = "identified" if all(determined) else "underdetermined"
    # undetermined coeffs stay 0 provisionally but marked via status
    out_coeffs: list[int | None] = []
    for i in range(n):
        if determined[i]:
            out_coeffs.append(coeffs[i])
        else:
            out_coeffs.append(0)  # provisional zero
    return out_coeffs, status


def coefficients_to_ast(coeffs: Sequence[int | None], feature_names: Sequence[str]) -> dict:
    terms = []
    for c, name in zip(coeffs, feature_names):
        if c is None or int(c) == 0:
            continue
        if name == "1":
            terms.append({"op": "CONSTANT", "value": 1})
        elif "*" in name:
            parts = name.split("*")
            terms.append(
                {
                    "op": "AND",
                    "args": [{"op": "VARIABLE", "name": p} for p in parts],
                }
            )
        else:
            terms.append({"op": "VARIABLE", "name": name})
    if not terms:
        return {"op": "CONSTANT", "value": 0}
    if len(terms) == 1:
        return terms[0]
    return canonicalize_ast({"op": "XOR", "args": terms})


def output_signature(fam: HypothesisFamily, output_j: int) -> tuple[int, ...]:
    """Response bit across basis rows ordered by pivot."""
    if (fam.conflict_mask >> output_j) & 1:
        return ("conflict",)  # type: ignore[return-value]
    sig = []
    for pivot in sorted(fam.basis.keys()):
        row: BasisRow = fam.basis[pivot]
        sig.append((row.output_mask >> output_j) & 1)
    return tuple(sig)


def extract_cognons(
    kernel: LearningKernel,
    domain_id: str,
    *,
    next_id_fn,
) -> list[Cognon]:
    """
    General-purpose extraction: group outputs by (degree, signature),
    solve canonical representative, create Cognons.
    """
    # Choose lowest consistent degree per output
    selected: dict[int, int] = {}
    for j in range(kernel.state_dim):
        for deg in range(1, kernel.max_degree + 1):
            fam = kernel.gf2_families.get(domain_id, {}).get(deg)
            if fam is None:
                continue
            if (fam.conflict_mask >> j) & 1:
                continue
            selected[j] = deg
            break

    # Group by (degree, signature)
    groups: dict[tuple, list[int]] = {}
    for j, deg in selected.items():
        fam = kernel.gf2_families[domain_id][deg]
        sig = output_signature(fam, j)
        # skip all-zero signatures with empty basis? still useful as identity
        key = (deg, sig)
        groups.setdefault(key, []).append(j)

    cognons: list[Cognon] = []
    for (deg, sig), channels in groups.items():
        if sig == ("conflict",):
            continue
        # skip pure zero with no constraints? Still allow if basis empty -> constant 0 candidate
        fam = kernel.gf2_families[domain_id][deg]
        coeffs, status = _solve_gf2_coefficients(fam, channels[0])
        names = binary_feature_names(kernel.n_z, deg)
        # Map z names to x/a for readability in schema
        rename = {}
        for i in range(kernel.state_dim):
            rename[f"z{i}"] = f"x{i}"
        for i in range(kernel.action_dim):
            rename[f"z{kernel.state_dim + i}"] = f"a{i}"

        def rename_ast(node: dict) -> dict:
            if node.get("op") == "VARIABLE":
                return {"op": "VARIABLE", "name": rename.get(node["name"], node["name"])}
            if "args" in node:
                return {**node, "args": [rename_ast(a) for a in node["args"]]}
            return node

        raw_ast = coefficients_to_ast(coeffs, names)
        ast = rename_ast(raw_ast)
        # Collect evidence from basis
        evid: set[str] = set()
        for row in fam.basis.values():
            evid |= row.evidence
        # Feature indices with nonzero coeffs
        feat_idx = tuple(i for i, c in enumerate(coeffs) if c)
        # Zero constant-only with empty evidence and no basis -> skip creating unit
        if not feat_idx and not fam.basis:
            continue
        # Identified all-zero effect: keep an explicit CONSTANT 0 Cognon so the
        # graph path can cover the channel (Mission 2 Cognon causality).
        if not feat_idx and status == "underdetermined":
            continue
        if not feat_idx and status == "identified":
            ast = {"op": "CONSTANT", "value": 0}

        cid = next_id_fn()
        cognons.append(
            Cognon(
                id=cid,
                version=1,
                domain_id=domain_id,
                field="gf2",
                model_degree=deg,
                input_schema=tuple(
                    ["x0", "x1", "x2", "x3", "x4", "x5", "a0", "a1"][: kernel.n_z]
                ),
                feature_indices=feat_idx,
                output_bindings=tuple(sorted(channels)),
                function_ast=ast,
                constraint_basis_id=f"{domain_id}:gf2:d{deg}",
                evidence_ids=tuple(sorted(evid)),
                conflicting_evidence_ids=tuple(sorted(fam.conflict_evidence)),
                parent_ids=(),
                status="candidate" if status == "underdetermined" else status,
                usage_count=0,
            )
        )
    return cognons
