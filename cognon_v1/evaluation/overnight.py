"""Overnight scientific controls: transfer A/B/C + entity/property discovery."""

from __future__ import annotations

from fractions import Fraction
from typing import Any
import time

from cognon_v1.core.factors import EntityPropertyModel, propose_factors, xor_delta, intervene_split
from cognon_v1.core.mind import Mind
from cognon_v1.environments.entity_world import EntityWorld, PROPERTIES


def _affine_family(a: int, b: int, xs: list[int]) -> list[tuple[dict, int]]:
    return [({"v": x}, a * x + b) for x in xs]


def measure_transfer(*, max_seconds: float = 8.0) -> dict[str, Any]:
    """
    A: Fresh mind on new affine family.
    B: Mind that previously learned related affines (with abstraction).
    C: Same prior learning but discovery with allow_library=False.
    """
    train_families = [
        (3, 1, [0, 1, 2, 3, 4]),
        (3, 1, [5, 6, 7]),  # same a,b different xs — feeds abstraction
        (3, 1, [8, 9]),
    ]
    test_xs = [10, 11, 12, 13, 14]
    test_obs = _affine_family(3, 1, test_xs)

    # --- A fresh (search path; closed-form disabled so Abs transfer is measurable) ---
    t0 = time.time()
    mind_a = Mind()
    res_a = mind_a.learn_from_pairs(
        test_obs[:3],
        ["v"],
        allow_library=True,
        max_seconds=max_seconds,
        allow_closed_form=False,
    )
    hold_a = []
    if res_a.get("cognon_id"):
        for env, y in test_obs[3:]:
            pred = mind_a.predict_value(res_a["cognon_id"], env)
            hold_a.append(Fraction(pred) == Fraction(y))
    time_a = time.time() - t0

    # --- B with prior + library ---
    t0 = time.time()
    mind_b = Mind()
    for fam in train_families:
        a, b, xs = fam
        mind_b.learn_from_pairs(
            _affine_family(a, b, xs),
            ["v"],
            allow_library=True,
            max_seconds=max_seconds,
            allow_closed_form=True,
        )
    # new related family with sparse examples — should reuse Abs (force search)
    sparse = _affine_family(3, 1, [10, 11])
    res_b = mind_b.learn_from_pairs(
        sparse,
        ["v"],
        allow_library=True,
        max_seconds=max_seconds,
        allow_closed_form=False,
    )
    hold_b = []
    if res_b.get("cognon_id"):
        for env, y in test_obs:
            pred = mind_b.predict_value(res_b["cognon_id"], env)
            hold_b.append(Fraction(pred) == Fraction(y))
    time_b = time.time() - t0

    # --- C prior but library disabled at test discovery ---
    t0 = time.time()
    mind_c = Mind()
    for fam in train_families:
        a, b, xs = fam
        mind_c.learn_from_pairs(
            _affine_family(a, b, xs),
            ["v"],
            allow_library=True,
            max_seconds=max_seconds,
            allow_closed_form=True,
        )
    res_c = mind_c.learn_from_pairs(
        sparse,
        ["v"],
        allow_library=False,
        max_seconds=max_seconds,
        allow_closed_form=False,
    )
    hold_c = []
    if res_c.get("cognon_id"):
        for env, y in test_obs:
            pred = mind_c.predict_value(res_c["cognon_id"], env)
            hold_c.append(Fraction(pred) == Fraction(y))
    time_c = time.time() - t0

    def pack(res, hold, elapsed, mind):
        return {
            "cognon_id": res.get("cognon_id"),
            "expression": (res.get("best") or {}).get("expression"),
            "uses_library": (res.get("best") or {}).get("uses_library"),
            "candidates_evaluated": res.get("candidates_evaluated"),
            "holdout_accuracy": (sum(hold) / len(hold)) if hold else 0.0,
            "holdout_n": len(hold),
            "elapsed_s": elapsed,
            "library_size": len(mind.library),
            "cognon_count": len(mind.cognons),
            "meta": res.get("meta"),
        }

    out = {
        "A_fresh": pack(res_a, hold_a, time_a, mind_a),
        "B_with_abstractions": pack(res_b, hold_b, time_b, mind_b),
        "C_abstractions_disabled": pack(res_c, hold_c, time_c, mind_c),
    }
    # causal claim: B should use library OR need fewer candidates than C when abstraction helps
    out["transfer_signal"] = {
        "B_used_library": bool((res_b.get("best") or {}).get("uses_library")),
        "B_candidates": res_b.get("candidates_evaluated"),
        "C_candidates": res_c.get("candidates_evaluated"),
        "B_holdout": out["B_with_abstractions"]["holdout_accuracy"],
        "C_holdout": out["C_abstractions_disabled"]["holdout_accuracy"],
        "A_holdout": out["A_fresh"]["holdout_accuracy"],
        "abstraction_events": [
            e for e in mind_b.events if e.get("kind") == "abstraction_accepted"
        ],
    }
    return out


def measure_entity_property(*, seed: int = 7) -> dict[str, Any]:
    world = EntityWorld(seed=seed, n_entities=4)
    model = EntityPropertyModel()
    # teach subset of assignments
    train = []
    for e in ["E0", "E1", "E2"]:
        for p in PROPERTIES:
            obs = world.observe(e, p)
            model.observe_assignment(e, p, obs["value"], evidence_id=f"{e}:{p}")
            train.append((e, p, obs["value"]))

    # predict held-out entity E3 properties after seeing mass only
    obs_mass = world.observe("E3", "mass")
    model.observe_assignment("E3", "mass", obs_mass["value"], "E3:mass")

    # memorization baseline: only known cells
    mem_correct = 0
    model_correct = 0
    n = 0
    for e, p, truth in world.holdout_pairs(12):
        n += 1
        mem = model.predict(e, p)
        if mem == truth:
            mem_correct += 1
            model_correct += 1
        elif mem is None:
            # cannot invent — correctly unresolved
            pass

    # factor change-matrix toy: two vars always co-change
    rows = [
        [1, 1, 0, 0],
        [1, 1, 0, 1],
        [0, 0, 1, 0],
        [1, 1, 0, 0],
    ]
    factors = propose_factors(rows, ["a", "b", "c", "d"])
    # intervene: move a without b
    split = intervene_split(
        factors[0] if factors else None,
        {"a": [1], "b": [0], "c": [0], "d": [0]},
    ) if factors else None

    return {
        "train_assignments": len(train),
        "entities": list(model.entities),
        "properties": sorted(model.properties),
        "E3_mass": model.predict("E3", "mass"),
        "E3_charge_known": model.predict("E3", "charge") is not None,
        "memorization_holdout_acc": mem_correct / max(n, 1),
        "unresolved_when_unknown": model.predict("E3", "hue") is None,
        "mass_reused_across": model.transfer_property("mass"),
        "factor_hypotheses": [
            {
                "id": f.factor_id,
                "vars": f.variable_ids,
                "status": f.status,
                "notes": f.notes,
            }
            for f in factors
        ],
        "intervention_split": {
            "status": split.status if split else None,
            "notes": split.notes if split else None,
        },
        "supplied_assumptions": [
            "entity and property tokens supplied as observation fields",
            "no vision; values are numeric probes",
            "model stores assignments — does not invent unobserved cells",
        ],
    }


def run_overnight_suite() -> dict[str, Any]:
    t0 = time.time()
    transfer = measure_transfer()
    entities = measure_entity_property()
    return {
        "elapsed_s": time.time() - t0,
        "transfer": transfer,
        "entities": entities,
        "verdict_notes": [
            "Transfer is VERIFIED only if B shows library use or clear candidate/holdout advantage vs C/A.",
            "Entity model is assignment memory + factor hypotheses — not unrestricted concept formation.",
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_overnight_suite(), indent=2, default=str))
