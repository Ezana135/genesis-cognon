"""Overnight architecture: general mind, abstraction transfer, entities."""

from __future__ import annotations

from fractions import Fraction

from cognon_v1.core.mind import Mind
from cognon_v1.core.typesystem import UNKNOWN
from cognon_v1.evaluation.overnight import measure_entity_property, measure_transfer
from cognon_v1.core.cognon import eval_ast


def test_unknown_not_zero():
    assert UNKNOWN != 0
    assert repr(UNKNOWN) == "UNKNOWN"


def test_learn_affine_and_predict():
    mind = Mind()
    obs = [({"v": x}, 2 * x + 5) for x in range(0, 6)]
    res = mind.learn_from_pairs(obs, ["v"], max_seconds=6.0)
    assert res.get("cognon_id")
    y = mind.predict_value(res["cognon_id"], {"v": 10})
    assert Fraction(y) == Fraction(25)


def test_prediction_before_outcome():
    mind = Mind()
    obs = [({"v": x}, 3 * x) for x in range(0, 5)]
    res = mind.learn_from_pairs(obs, ["v"], max_seconds=6.0)
    rec = mind.commit_prediction(res["cognon_id"], {"v": 7})
    assert rec.outcome is None
    out = mind.observe_outcome(rec.prediction_id, 21)
    assert out["residual"] == 0 or out["residual"] == 0.0


def test_speculative_not_committed():
    mind = Mind()
    obs = [({"v": x}, x + 1) for x in range(4)]
    res = mind.learn_from_pairs(obs, ["v"], max_seconds=6.0)
    hyp = mind.speculative(res["cognon_id"], {"v": 100})
    assert hyp["committed_as_observation"] is False
    assert len(mind.experiences) == 0


def test_transfer_suite_runs():
    result = measure_transfer(max_seconds=5.0)
    assert "A_fresh" in result
    assert "B_with_abstractions" in result
    assert "C_abstractions_disabled" in result
    # B should at least learn something
    assert result["B_with_abstractions"]["holdout_accuracy"] >= 0.5


def test_entity_property_experiment():
    r = measure_entity_property(seed=3)
    assert r["unresolved_when_unknown"] is True
    assert "mass" in r["properties"]
    assert r["intervention_split"]["status"] in ("split", "supported", "candidate")


def test_apply_library_eval():
    env = {
        "v": 4,
        "F": {
            "params": ["v"],
            "ast": {
                "op": "ADD",
                "args": [
                    {"op": "MULTIPLY", "args": [{"op": "CONSTANT", "value": 3}, {"op": "VARIABLE", "name": "v"}]},
                    {"op": "CONSTANT", "value": 1},
                ],
            },
        },
    }
    ast = {"op": "APPLY", "fn": "F", "args": [{"op": "VARIABLE", "name": "v"}]}
    assert Fraction(eval_ast(ast, env)) == Fraction(13)
