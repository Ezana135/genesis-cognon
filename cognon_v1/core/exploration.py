"""Informative experiment selection via information gain / rank improvement."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .algebra import pack_bits, predict_delta
from .features import binary_features, combine_za
from .learner import LearningKernel


def information_gain(candidate_predictions: Sequence[Any]) -> float:
    """
    For a finite candidate set partitioned by predicted outcome.
    IG = log2(N) - sum(p_g * log2(n_g))
    """
    N = len(candidate_predictions)
    if N <= 1:
        return 0.0
    groups: dict[Any, int] = {}
    for p in candidate_predictions:
        key = p if not isinstance(p, list) else tuple(p)
        groups[key] = groups.get(key, 0) + 1
    h_after = 0.0
    for n_g in groups.values():
        p_g = n_g / N
        h_after += p_g * math.log2(n_g)
    return math.log2(N) - h_after


def select_action_by_rank_gain(
    kernel: LearningKernel,
    domain_id: str,
    state: Sequence[int],
    actions: Sequence[Sequence[int]],
    *,
    degree: int = 1,
    costs: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Prefer actions whose feature vector is outside the current span."""
    fam = kernel.gf2_families.get(domain_id, {}).get(degree)
    if fam is None or not actions:
        return {"status": "no_family", "action": None}

    costs = list(costs) if costs is not None else [1.0] * len(actions)
    best = None
    best_score = -1.0
    reports = []

    for action, cost in zip(actions, costs):
        z = combine_za(state, action)
        feats = binary_features(z, degree=degree)
        pred = predict_delta(fam.basis, pack_bits(feats))
        residual = 0
        if pred["status"] == "underdetermined":
            residual = int(pred["unresolved_features"]).bit_count()
        # Potential rank improvement: residual nonzero for consistent channels
        n_consistent = sum(
            1 for j in range(kernel.state_dim) if not ((fam.conflict_mask >> j) & 1)
        )
        gain = float(residual) * n_consistent
        score = gain / max(float(cost), 1e-9)
        reports.append(
            {
                "action": list(action),
                "residual_bits": residual,
                "gain": gain,
                "score": score,
                "predict_status": pred["status"],
            }
        )
        if score > best_score:
            best_score = score
            best = list(action)

    if best is None or best_score <= 0:
        return {
            "status": "no_informative_action",
            "action": None,
            "reports": reports,
        }
    return {"status": "selected", "action": best, "score": best_score, "reports": reports}


def select_by_candidate_disagreement(
    candidates: Sequence[Any],
    probe_predictions: Sequence[Sequence[Any]],
    costs: Sequence[float] | None = None,
) -> dict[str, Any]:
    """
    candidates: list of candidate function ids/objects
    probe_predictions[i][j] = prediction of candidate j on probe i
    """
    costs = list(costs) if costs is not None else [1.0] * len(probe_predictions)
    best_i = None
    best_score = -1.0
    for i, preds in enumerate(probe_predictions):
        ig = information_gain(preds)
        score = ig / max(costs[i], 1e-9)
        if score > best_score:
            best_score = score
            best_i = i
    return {"index": best_i, "score": best_score, "ig": information_gain(probe_predictions[best_i]) if best_i is not None else 0.0}
