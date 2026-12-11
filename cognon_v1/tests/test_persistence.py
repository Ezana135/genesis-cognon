from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.core.runtime import CognonRuntime  # noqa: E402
from cognon_v1.environments.binary_world import BinaryToggleWorld  # noqa: E402


def test_restart_recovers_knowledge():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "p.sqlite"
        rt = CognonRuntime(db)
        world = BinaryToggleWorld()
        domain = "persist"
        for action in ([0, 0], [1, 0], [0, 1]):
            world.reset([0] * 6)
            b, a = world.step(action)
            rt.submit_binary(domain, b, action, a)
        pred1 = rt.predict_readonly(domain, [0] * 6, [1, 1])
        n_obs = rt.snapshot()["observations"]
        rt.store.close()

        rt2 = CognonRuntime(db)
        assert rt2.snapshot()["observations"] == n_obs
        pred2 = rt2.predict_readonly(domain, [0] * 6, [1, 1])
        assert pred2.get("status") == pred1.get("status")
        assert pred2.get("predicted_after") == pred1.get("predicted_after")


def test_duplicate_observation_rejected():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "d.sqlite")
        from cognon_v1.core.observation import make_observation

        obs = make_observation(
            domain_id="d",
            sequence_number=1,
            state_before=[0] * 6,
            action=[0, 0],
            state_after=[0] * 6,
            observation_id="fixed-id",
        )
        rt.process_transition(obs)
        try:
            rt.process_transition(obs)
            assert False, "expected duplicate rejection"
        except ValueError:
            pass
