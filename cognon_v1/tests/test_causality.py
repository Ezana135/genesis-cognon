"""Mission 2 causal proofs: Cognon ablation + prediction-before-outcome."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.core.runtime import CognonRuntime  # noqa: E402
from cognon_v1.environments.binary_world import BinaryToggleWorld  # noqa: E402


def _train(rt: CognonRuntime, domain: str) -> None:
    world = BinaryToggleWorld()
    for action in ([0, 0], [1, 0], [0, 1]):
        world.reset([0] * 6)
        b, a = world.step(action)
        rt.submit_binary(domain, b, action, a)
    for i in range(6):
        st = [0] * 6
        st[i] = 1
        world.reset(st)
        b, a = world.step([0, 0])
        rt.submit_binary(domain, b, [0, 0], a)


def test_cognon_ablation_changes_require_cognon_path():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "c.sqlite")
        domain = "causal"
        _train(rt, domain)
        assert rt.graph.cognons, "expected cognons after training"
        with_c = rt.predict(domain, [0] * 6, [1, 1], mode="require_cognon")
        assert with_c.get("status") == "entailed_within_model", with_c
        assert with_c.get("path") == "cognon"
        assert with_c.get("predicted_after") == [1, 1, 1, 0, 1, 1]

        disabled = set(rt.graph.cognons.keys())
        without = rt.predict(
            domain, [0] * 6, [1, 1], mode="require_cognon", disabled_ids=disabled
        )
        assert without.get("status") != "entailed_within_model", without
        # restore
        restored = rt.predict(domain, [0] * 6, [1, 1], mode="require_cognon")
        assert restored.get("predicted_after") == with_c.get("predicted_after")


def test_prediction_committed_before_outcome():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "p.sqlite")
        domain = "pre"
        world = BinaryToggleWorld()
        for action in ([0, 0], [1, 0], [0, 1]):
            world.reset([0] * 6)
            b, a = world.step(action)
            rt.submit_binary(domain, b, action, a)

        pred = rt.commit_prediction(domain, [0] * 6, [1, 1])
        assert pred["committed_before_outcome"] is True
        assert pred["observation_id"] is None
        assert pred.get("predicted_after") == [1, 1, 1, 0, 1, 1]

        world.reset([0] * 6)
        _, after = world.step([1, 1])
        report = rt.observe_outcome(pred["id"], after)
        assert report["prediction"]["id"] == pred["id"]
        assert report["prediction"]["error_status"] == "match"
