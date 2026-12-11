"""General typed Cognon contract — not tied to 6-input binary worlds."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import time
import uuid

from .cognon import eval_ast, canonicalize_ast, ast_to_string
from .typesystem import UNKNOWN, TypedValue, TypeName, types_compatible


ORIGINS = {
    "supplied_primitive",
    "learned_empirical",
    "mathematically_derived",
    "reused_abstraction",
    "unverified_hypothesis",
}


@dataclass
class Port:
    name: str
    type: TypeName


@dataclass
class GeneralCognon:
    id: str
    version: int
    typed_inputs: list[Port]
    typed_outputs: list[Port]
    context_condition: dict  # declarative predicate or {}
    expression: dict  # AST; may reference APPLY_LIB
    uncertainty_model: str  # "deterministic" | "candidate_set" | "unresolved"
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    dependencies: list[str]  # other cognon / library ids
    applicability: dict  # domain tags, type signatures
    usage_statistics: dict
    computation_cost: float
    origin: str
    status: str = "active"  # active | restricted | retired | hypothesis
    created_ms: int = 0

    def __post_init__(self) -> None:
        if self.origin not in ORIGINS:
            raise ValueError(f"bad origin {self.origin}")
        if not self.created_ms:
            self.created_ms = int(time.time() * 1000)

    def input_types(self) -> dict[str, TypeName]:
        return {p.name: p.type for p in self.typed_inputs}

    def output_types(self) -> dict[str, TypeName]:
        return {p.name: p.type for p in self.typed_outputs}

    def can_bind(self, env_types: dict[str, TypeName]) -> bool:
        for p in self.typed_inputs:
            if p.name not in env_types:
                return False
            if not types_compatible(p.type, env_types[p.name]):
                return False
        return True

    def evaluate(self, env: dict[str, Any], *, library: dict | None = None) -> dict[str, Any]:
        """Evaluate expression; propagate Unknown; never substitute 0 for Unknown."""
        if self.status in {"retired", "restricted", "hypothesis"}:
            return {out.name: UNKNOWN for out in self.typed_outputs}
        for p in self.typed_inputs:
            if p.name not in env:
                return {out.name: UNKNOWN for out in self.typed_outputs}
            if isinstance(env[p.name], TypedValue):
                if not env[p.name].known or not types_compatible(p.type, env[p.name].type):
                    return {out.name: UNKNOWN for out in self.typed_outputs}
            value = env[p.name].value if isinstance(env[p.name], TypedValue) else env[p.name]
            if p.type in {"int", "rational"}:
                from .expr_search import numeric
                try:
                    q = numeric(value)
                    if p.type == "int" and q.denominator != 1:
                        return {out.name: UNKNOWN for out in self.typed_outputs}
                except (ValueError, TypeError, OverflowError):
                    return {out.name: UNKNOWN for out in self.typed_outputs}
            elif p.type == "bool" and value not in (0, 1, False, True):
                return {out.name: UNKNOWN for out in self.typed_outputs}
            elif p.type == "seq" and not isinstance(value, (list, tuple)):
                return {out.name: UNKNOWN for out in self.typed_outputs}
        flat = {
            k: (v.value if isinstance(v, TypedValue) else v) for k, v in env.items()
        }
        for p in self.typed_inputs:
            if p.type in {"int", "rational"}:
                from .expr_search import numeric
                flat[p.name] = numeric(flat[p.name])
        # inject library callables
        if library:
            for lid, fn in library.items():
                flat[lid] = fn
        try:
            if self.context_condition.get("op"):
                if not bool(eval_ast(self.context_condition, flat, budget=[1_000])):
                    return {out.name: UNKNOWN for out in self.typed_outputs}
            result = eval_ast(self.expression, flat, budget=[50_000])
        except KeyError:
            return {out.name: UNKNOWN for out in self.typed_outputs}
        except Exception:
            return {out.name: UNKNOWN for out in self.typed_outputs}
        # single-output convention: expression returns one value or dict
        if isinstance(result, dict):
            return result
        if len(self.typed_outputs) == 1:
            return {self.typed_outputs[0].name: result}
        return {"y": result}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GeneralCognon":
        inputs = [Port(**p) if isinstance(p, dict) else p for p in d["typed_inputs"]]
        outputs = [Port(**p) if isinstance(p, dict) else p for p in d["typed_outputs"]]
        return cls(
            id=d["id"],
            version=int(d["version"]),
            typed_inputs=inputs,
            typed_outputs=outputs,
            context_condition=dict(d.get("context_condition") or {}),
            expression=dict(d["expression"]),
            uncertainty_model=str(d.get("uncertainty_model") or "deterministic"),
            supporting_evidence=list(d.get("supporting_evidence") or []),
            contradicting_evidence=list(d.get("contradicting_evidence") or []),
            dependencies=list(d.get("dependencies") or []),
            applicability=dict(d.get("applicability") or {}),
            usage_statistics=dict(d.get("usage_statistics") or {}),
            computation_cost=float(d.get("computation_cost") or 1.0),
            origin=str(d["origin"]),
            status=str(d.get("status") or "active"),
            created_ms=int(d.get("created_ms") or 0),
        )


def make_cognon(
    *,
    expression: dict,
    inputs: list[tuple[str, TypeName]],
    outputs: list[tuple[str, TypeName]] | None = None,
    origin: str = "learned_empirical",
    evidence: list[str] | None = None,
    dependencies: list[str] | None = None,
    cost: float = 1.0,
) -> GeneralCognon:
    outs = outputs or [("y", "rational")]
    return GeneralCognon(
        id="G" + str(uuid.uuid4())[:8],
        version=1,
        typed_inputs=[Port(n, t) for n, t in inputs],
        typed_outputs=[Port(n, t) for n, t in outs],
        context_condition={},
        expression=canonicalize_ast(expression),
        uncertainty_model="deterministic",
        supporting_evidence=list(evidence or []),
        contradicting_evidence=[],
        dependencies=list(dependencies or []),
        applicability={"expr": ast_to_string(expression)},
        usage_statistics={"success": 0, "fail": 0},
        computation_cost=cost,
        origin=origin,
    )
