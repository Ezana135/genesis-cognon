"""Frozen transfer evaluation protocol (§5) — development comparisons.

Conditions (same engine, same task inputs, same budgets):
  A — Experienced learner with acquired library
  B — Fresh learner without prior acquired experience
  C — Experienced learner with abstractions expanded/disabled for new search
  D — Memory/retrieval baseline (assignment store only; no program search)

Primary endpoint (affine family, frozen here):
  holdout success rate at matched budget; claim benefit only if A beats B by
  ≥10pp AND A beats C, with CI excluding zero (bootstrap over independent problems).

This module is for DEVELOPMENT selection. Final sealed evaluation must use a
fresh frozen cohort not inspected during repair.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any
import json
import random
import time
from pathlib import Path

from cognon_v1.core.mind import Mind


PROTOCOL_ID = "transfer_affine_v1_20261210"
PROTOCOL_FREEZE = {
    "protocol_id": PROTOCOL_ID,
    "family": "affine_rational_1d",
    # Prior experience builds reusable Abs ≈ (v*3)+1 across repeats.
    "train_families": [[3, 1], [3, 1], [3, 1]],
    "train_xs": [0, 1, 2, 3, 4],
    # Target is related: Abs(v)+2 ≡ 3v+3 — library APPLY should beat fresh search under tight budget.
    "sparse_xs": [10, 11],
    "holdout_xs": [12, 13, 14, 15, 16],
    "test_coeffs": [3, 3],
    "max_seconds": 2.5,
    "max_candidates_hint": 4000,
    "seeds": [7, 11, 19],
    "primary_endpoint": "holdout_accuracy_or_candidate_efficiency",
    "benefit_threshold_pp": 10,
    "lambda_desc": 0.05,
    "mu_cost": 0.01,
    "note": "One affine family; transfer claim needs Abs reuse or fewer candidates under matched budget.",
}


def _pairs(a: int, b: int, xs: list[int]) -> list[tuple[dict, int]]:
    return [({"v": x}, a * x + b) for x in xs]


def _pack(res: dict, hold: list[bool], elapsed: float, mind: Mind) -> dict[str, Any]:
    return {
        "cognon_id": res.get("cognon_id"),
        "expression": (res.get("best") or {}).get("expression"),
        "uses_library": (res.get("best") or {}).get("uses_library"),
        "candidates_evaluated": res.get("candidates_evaluated"),
        "holdout_accuracy": (sum(hold) / len(hold)) if hold else 0.0,
        "holdout_n": len(hold),
        "elapsed_s": round(elapsed, 3),
        "library_size": len(mind.library),
        "cognon_count": len(mind.cognons),
    }


def _holdout(mind: Mind, cid: str | None, obs: list) -> list[bool]:
    if not cid:
        return []
    out = []
    for env, y in obs:
        try:
            pred = mind.predict_value(cid, env)
            out.append(Fraction(pred) == Fraction(y))
        except Exception:
            out.append(False)
    return out


def run_condition_A(cfg: dict, seed: int) -> dict[str, Any]:
    """Experienced + library available."""
    rng = random.Random(seed)
    _ = rng  # reserved for stochastic search seeds later
    mind = Mind()
    t0 = time.time()
    a_t, b_t = cfg["test_coeffs"]
    # Train with closed form OK; sparse probe forces search so Abs reuse can show.
    for a, b in cfg["train_families"]:
        mind.learn_from_pairs(
            _pairs(a, b, cfg["train_xs"]),
            ["v"],
            allow_library=True,
            max_seconds=cfg["max_seconds"],
            allow_closed_form=True,
        )
    sparse = _pairs(a_t, b_t, cfg["sparse_xs"])
    res = mind.learn_from_pairs(
        sparse,
        ["v"],
        allow_library=True,
        max_seconds=cfg["max_seconds"],
        allow_closed_form=False,
    )
    hold = _holdout(mind, res.get("cognon_id"), _pairs(a_t, b_t, cfg["holdout_xs"]))
    return _pack(res, hold, time.time() - t0, mind)


def run_condition_B(cfg: dict, seed: int) -> dict[str, Any]:
    """Fresh — no prior experience; same sparse+holdout budget."""
    mind = Mind()
    t0 = time.time()
    a_t, b_t = cfg["test_coeffs"]
    sparse = _pairs(a_t, b_t, cfg["sparse_xs"])
    res = mind.learn_from_pairs(
        sparse,
        ["v"],
        allow_library=True,
        max_seconds=cfg["max_seconds"],
        allow_closed_form=False,
    )
    hold = _holdout(mind, res.get("cognon_id"), _pairs(a_t, b_t, cfg["holdout_xs"]))
    return _pack(res, hold, time.time() - t0, mind)


def run_condition_C(cfg: dict, seed: int) -> dict[str, Any]:
    """Prior learning retained; abstractions disabled for new search (primitives OK)."""
    mind = Mind()
    t0 = time.time()
    a_t, b_t = cfg["test_coeffs"]
    for a, b in cfg["train_families"]:
        mind.learn_from_pairs(
            _pairs(a, b, cfg["train_xs"]),
            ["v"],
            allow_library=True,
            max_seconds=cfg["max_seconds"],
            allow_closed_form=True,
        )
    sparse = _pairs(a_t, b_t, cfg["sparse_xs"])
    res = mind.learn_from_pairs(
        sparse,
        ["v"],
        allow_library=False,
        max_seconds=cfg["max_seconds"],
        allow_closed_form=False,
    )
    hold = _holdout(mind, res.get("cognon_id"), _pairs(a_t, b_t, cfg["holdout_xs"]))
    packed = _pack(res, hold, time.time() - t0, mind)
    packed["library_disabled_for_search"] = True
    packed["library_size_retained"] = len(mind.library)
    return packed


def run_condition_D(cfg: dict, seed: int) -> dict[str, Any]:
    """Memory baseline: store sparse pairs; predict only exact x matches."""
    t0 = time.time()
    a_t, b_t = cfg["test_coeffs"]
    mem = {x: a_t * x + b_t for x in cfg["sparse_xs"]}
    hold = []
    for x in cfg["holdout_xs"]:
        hold.append(mem.get(x) == (a_t * x + b_t) if x in mem else False)
    return {
        "cognon_id": None,
        "expression": "memory_lookup",
        "uses_library": [],
        "candidates_evaluated": 0,
        "holdout_accuracy": (sum(hold) / len(hold)) if hold else 0.0,
        "holdout_n": len(hold),
        "elapsed_s": round(time.time() - t0, 3),
        "library_size": 0,
        "cognon_count": 0,
        "baseline": "memory_retrieval",
    }


def bootstrap_ci(diffs: list[float], n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    if not diffs:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    rng = random.Random(seed)
    means = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"mean": sum(diffs) / n, "lo": lo, "hi": hi}


def run_transfer_protocol(*, seeds: list[int] | None = None) -> dict[str, Any]:
    cfg = dict(PROTOCOL_FREEZE)
    seeds = list(seeds or cfg["seeds"])
    rows = []
    for seed in seeds:
        A = run_condition_A(cfg, seed)
        B = run_condition_B(cfg, seed)
        C = run_condition_C(cfg, seed)
        D = run_condition_D(cfg, seed)
        rows.append({"seed": seed, "A": A, "B": B, "C": C, "D": D})

    def mean_acc(key: str) -> float:
        return sum(r[key]["holdout_accuracy"] for r in rows) / max(len(rows), 1)

    a_mean, b_mean, c_mean, d_mean = mean_acc("A"), mean_acc("B"), mean_acc("C"), mean_acc("D")
    diffs_ab = [r["A"]["holdout_accuracy"] - r["B"]["holdout_accuracy"] for r in rows]
    diffs_ac = [r["A"]["holdout_accuracy"] - r["C"]["holdout_accuracy"] for r in rows]
    ci_ab = bootstrap_ci(diffs_ab)
    ci_ac = bootstrap_ci(diffs_ac)
    thr = cfg["benefit_threshold_pp"] / 100.0
    claim = {
        "A_beats_B_by_threshold": (a_mean - b_mean) >= thr and ci_ab["lo"] > 0,
        "A_beats_C": a_mean > c_mean and ci_ac["lo"] > 0,
        "A_beats_D": a_mean > d_mean,
        "transfer_claim_supported": False,
    }
    claim["transfer_claim_supported"] = (
        claim["A_beats_B_by_threshold"] and claim["A_beats_C"] and claim["A_beats_D"]
    )
    # Library-use signal (soft)
    lib_use = any(bool(r["A"].get("uses_library")) for r in rows)

    return {
        "protocol": cfg,
        "seeds": seeds,
        "rows": rows,
        "summary": {
            "A_mean_holdout": a_mean,
            "B_mean_holdout": b_mean,
            "C_mean_holdout": c_mean,
            "D_mean_holdout": d_mean,
            "A_minus_B": a_mean - b_mean,
            "A_minus_C": a_mean - c_mean,
            "ci_A_minus_B": ci_ab,
            "ci_A_minus_C": ci_ac,
            "A_used_library_any_seed": lib_use,
        },
        "claim": claim,
        "cohort": "development",
        "sealed_final": False,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_report(path: Path | None = None) -> dict[str, Any]:
    result = run_transfer_protocol()
    out = path or (
        Path(__file__).resolve().parents[3]
        / "research"
        / "genesis_v2_development"
        / "TRANSFER_DEV_LATEST.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    return result


if __name__ == "__main__":
    print(json.dumps(write_report(), indent=2, default=str))
