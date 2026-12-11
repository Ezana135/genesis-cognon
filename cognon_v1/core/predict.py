"""Causal prediction paths: constraint solver + Cognon AST execution."""

from __future__ import annotations

from typing import Any, Sequence

from .cognon import eval_ast
from .graph import CognonGraph
from .learner import LearningKernel


def env_from_state_action(state: Sequence[int], action: Sequence[int]) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for i, v in enumerate(state):
        env[f"x{i}"] = int(v) & 1
        env[f"z{i}"] = int(v) & 1
    for i, v in enumerate(action):
        env[f"a{i}"] = int(v) & 1
        env[f"z{len(state) + i}"] = int(v) & 1
    return env


def predict_via_cognons(
    graph: CognonGraph,
    domain_id: str,
    state_before: Sequence[int],
    action: Sequence[int],
    *,
    state_dim: int = 6,
    disabled_ids: set[str] | None = None,
) -> dict[str, Any]:
    """
    Assemble delta predictions by evaluating Cognon ASTs bound to each output.
    If a channel has no active Cognon, it remains undetermined (not silently zero).
    """
    disabled_ids = disabled_ids or set()
    env = env_from_state_action(state_before, action)
    predicted = [None] * state_dim
    used: list[str | None] = [None] * state_dim
    statuses = ["underdetermined"] * state_dim
    evidence: set[str] = set()

    for j in range(state_dim):
        cids = graph.cognons_for_output(domain_id, j)
        active = [cid for cid in cids if cid not in disabled_ids and cid in graph.cognons]
        if not active:
            continue
        # Prefer identified over candidate
        ordered = sorted(
            active,
            key=lambda cid: 0 if graph.cognons[cid].status == "identified" else 1,
        )
        cid = ordered[0]
        c = graph.cognons[cid]
        if c.status == "inconsistent":
            statuses[j] = "inconsistent"
            continue
        try:
            bit = int(eval_ast(c.function_ast, env, budget=[10_000])) & 1
        except Exception as e:
            statuses[j] = f"eval_error:{e}"
            continue
        predicted[j] = bit
        used[j] = cid
        statuses[j] = "cognon_evaluated"
        evidence.update(c.evidence_ids)
        c.usage_count += 1

    if any(v is None for v in predicted):
        return {
            "status": "partial" if any(v is not None for v in predicted) else "underdetermined",
            "path": "cognon",
            "predicted_delta": predicted,
            "predicted_after": None,
            "channel_status": statuses,
            "cognon_ids": used,
            "evidence": sorted(evidence),
        }

    after = [int(s) ^ int(d) for s, d in zip(state_before, predicted)]
    return {
        "status": "entailed_within_model",
        "path": "cognon",
        "predicted_delta": predicted,
        "predicted_after": after,
        "channel_status": statuses,
        "cognon_ids": used,
        "evidence": sorted(evidence),
    }


def predict_hybrid(
    kernel: LearningKernel,
    graph: CognonGraph,
    domain_id: str,
    state_before: Sequence[int],
    action: Sequence[int],
    *,
    mode: str = "cognon_then_solver",
    disabled_ids: set[str] | None = None,
) -> dict[str, Any]:
    """
    mode:
      - solver: constraint basis only (baseline)
      - cognon: Cognon AST only
      - cognon_then_solver: use Cognons where available; fill gaps from solver
      - require_cognon: Cognon path must cover all channels or underdetermined
    """
    if mode == "solver":
        out = kernel.predict_binary(domain_id, state_before, action)
        out["path"] = "solver"
        return out

    cog = predict_via_cognons(
        graph,
        domain_id,
        state_before,
        action,
        state_dim=kernel.state_dim,
        disabled_ids=disabled_ids,
    )
    if mode == "cognon" or mode == "require_cognon":
        return cog

    # cognon_then_solver: fill None channels from solver
    if cog.get("status") == "entailed_within_model":
        return cog

    sol = kernel.predict_binary(domain_id, state_before, action)
    deltas = list(cog.get("predicted_delta") or [None] * kernel.state_dim)
    used = list(cog.get("cognon_ids") or [None] * kernel.state_dim)
    statuses = list(cog.get("channel_status") or ["underdetermined"] * kernel.state_dim)
    sol_delta = sol.get("predicted_delta") or [None] * kernel.state_dim
    for j in range(kernel.state_dim):
        if deltas[j] is None and sol_delta[j] is not None:
            deltas[j] = sol_delta[j]
            statuses[j] = f"solver:{sol.get('channel_status', ['?'])[j] if sol.get('channel_status') else sol.get('status')}"
            used[j] = None
    if any(v is None for v in deltas):
        return {
            "status": "partial" if any(v is not None for v in deltas) else "underdetermined",
            "path": "hybrid",
            "predicted_delta": deltas,
            "predicted_after": None,
            "channel_status": statuses,
            "cognon_ids": used,
            "evidence": sorted(set(cog.get("evidence") or []) | set(sol.get("evidence") or [])),
            "solver_status": sol.get("status"),
        }
    after = [int(s) ^ int(d) for s, d in zip(state_before, deltas)]
    return {
        "status": "entailed_within_model",
        "path": "hybrid",
        "predicted_delta": deltas,
        "predicted_after": after,
        "channel_status": statuses,
        "cognon_ids": used,
        "evidence": sorted(set(cog.get("evidence") or []) | set(sol.get("evidence") or [])),
        "solver_status": sol.get("status"),
    }
