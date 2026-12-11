"""Composition, substitution, and inverse reasoning over Cognon ASTs."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from .algebra import solve_affine_inverse
from .cognon import Cognon, canonicalize_ast, eval_ast, ast_to_string


MAX_EXPR_NODES = 256


def _count_nodes(node: dict) -> int:
    return 1 + sum(_count_nodes(a) for a in node.get("args", []))


def substitute(outer: dict, var_name: str, inner: dict) -> dict:
    if outer.get("op") == "VARIABLE" and outer.get("name") == var_name:
        return dict(inner)
    if "args" in outer:
        return {
            **outer,
            "args": [substitute(a, var_name, inner) for a in outer["args"]],
        }
    return dict(outer)


def compose(outer: Cognon, inner: Cognon, binding: str) -> Cognon:
    """
    Replace variable `binding` in outer with inner's expression.
    binding is the outer input name that should match inner's conceptual output.
    """
    if binding not in outer.input_schema and binding not in _vars(outer.function_ast):
        raise ValueError(f"outer does not use binding {binding}")
    expr = substitute(outer.function_ast, binding, inner.function_ast)
    if _count_nodes(expr) > MAX_EXPR_NODES:
        # retain reference-based form
        expr = {
            "op": "ADD" if outer.field == "rational" else "XOR",
            "args": [
                {"op": "REFERENCE", "id": outer.id},
                {"op": "REFERENCE", "id": inner.id},
            ],
        }
    else:
        expr = canonicalize_ast(expr)
    return Cognon(
        id="",  # assigned by structure manager
        version=1,
        domain_id=outer.domain_id,
        field=outer.field,
        model_degree=max(outer.model_degree, inner.model_degree),
        input_schema=tuple(
            sorted(set(outer.input_schema) | set(inner.input_schema) - {binding})
        ),
        feature_indices=(),
        output_bindings=outer.output_bindings,
        function_ast=expr,
        constraint_basis_id="",
        evidence_ids=tuple(sorted(set(outer.evidence_ids) | set(inner.evidence_ids))),
        conflicting_evidence_ids=(),
        parent_ids=(inner.id, outer.id),
        status="composed",
        usage_count=0,
    )


def _vars(node: dict) -> set[str]:
    if node.get("op") == "VARIABLE":
        return {node["name"]}
    out: set[str] = set()
    for a in node.get("args", []):
        out |= _vars(a)
    return out


def expressions_equivalent(a: dict, b: dict) -> bool:
    return ast_to_string(canonicalize_ast(a)) == ast_to_string(canonicalize_ast(b))


def extract_affine(ast: dict) -> dict[str, Any] | None:
    """
    Recognize y = a*x + b forms (rational ADD/MULTIPLY/CONSTANT/VARIABLE).
    Returns {a, b, var} or None.
    """
    node = canonicalize_ast(ast)
    # y = CONSTANT
    if node.get("op") == "CONSTANT":
        return {"a": Fraction(0), "b": Fraction(node["value"]), "var": None}
    # y = VARIABLE
    if node.get("op") == "VARIABLE":
        return {"a": Fraction(1), "b": Fraction(0), "var": node["name"]}
    # y = MULTIPLY(const, var)
    if node.get("op") == "MULTIPLY" and len(node.get("args", [])) == 2:
        a0, a1 = node["args"]
        if a0.get("op") == "CONSTANT" and a1.get("op") == "VARIABLE":
            return {"a": Fraction(a0["value"]), "b": Fraction(0), "var": a1["name"]}
        if a1.get("op") == "CONSTANT" and a0.get("op") == "VARIABLE":
            return {"a": Fraction(a1["value"]), "b": Fraction(0), "var": a0["name"]}
    # y = ADD(...)
    if node.get("op") == "ADD":
        a = Fraction(0)
        b = Fraction(0)
        var = None
        for term in node["args"]:
            if term.get("op") == "CONSTANT":
                b += Fraction(term["value"])
            elif term.get("op") == "VARIABLE":
                if var and var != term["name"]:
                    return None
                var = term["name"]
                a += Fraction(1)
            elif term.get("op") == "MULTIPLY" and len(term.get("args", [])) == 2:
                t0, t1 = term["args"]
                if t0.get("op") == "CONSTANT" and t1.get("op") == "VARIABLE":
                    if var and var != t1["name"]:
                        return None
                    var = t1["name"]
                    a += Fraction(t0["value"])
                elif t1.get("op") == "CONSTANT" and t0.get("op") == "VARIABLE":
                    if var and var != t0["name"]:
                        return None
                    var = t0["name"]
                    a += Fraction(t1["value"])
                else:
                    return None
            else:
                return None
        return {"a": a, "b": b, "var": var}
    return None


def solve_for_input(ast: dict, target_output, known: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Inverse reasoning for supported affine relationships.
    known may supply other variables; target_output is the desired output value.
    """
    known = known or {}
    affine = extract_affine(ast)
    if affine is None:
        return {"status": "UNSUPPORTED_RELATIONSHIP"}
    a, b, var = affine["a"], affine["b"], affine["var"]
    if var is None:
        # constant function
        if Fraction(target_output) == b:
            return {"status": "MULTIPLE_SOLUTIONS"}
        return {"status": "INCONSISTENT"}
    if var in known:
        # verify
        pred = a * Fraction(known[var]) + b
        if pred == Fraction(target_output):
            return {"status": "UNIQUE_SOLUTION", "x": Fraction(known[var]), "var": var}
        return {"status": "INCONSISTENT"}
    return {**solve_affine_inverse(a, b, target_output), "var": var}


def evaluate_cognon(cognon: Cognon, env: dict[str, Any], *, op_budget: int = 10_000) -> Any:
    budget = [op_budget]
    cognon.usage_count += 1
    return eval_ast(cognon.function_ast, env, budget=budget)
