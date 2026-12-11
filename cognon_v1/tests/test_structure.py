"""Structural Cognon grouping / split / compose tests."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.core.cognon import ast_to_string  # noqa: E402
from cognon_v1.core.runtime import CognonRuntime  # noqa: E402
from cognon_v1.environments.binary_world import BinaryToggleWorld  # noqa: E402


def test_cognon_groups_emerge():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "s.sqlite")
        world = BinaryToggleWorld()
        domain = "struct"
        for action in ([0, 0], [1, 0], [0, 1], [1, 1]):
            world.reset([0] * 6)
            b, a = world.step(action)
            rt.submit_binary(domain, b, action, a)
        for i in range(6):
            st = [0] * 6
            st[i] = 1
            world.reset(st)
            b, a = world.step([0, 0])
            rt.submit_binary(domain, b, [0, 0], a)
        cognons = [c for c in rt.graph.cognons.values() if c.domain_id == domain]
        # Expect groups roughly: {0,2}, {1,4,5}, maybe not channel 3
        bindings = [set(c.output_bindings) for c in cognons]
        assert any(set(b) == {0, 2} or {0, 2}.issubset(b) for b in bindings) or any(
            0 in b and 2 in b for b in bindings
        ), bindings
        # Connections are executable
        assert any(c.type == "READS" for c in rt.graph.connections)
        assert any(c.type == "PRODUCES" for c in rt.graph.connections)
