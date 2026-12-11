"""Learning and mandatory binary/numerical experiments."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.evaluation.experiments import (  # noqa: E402
    run_section_4_binary,
    run_section_7_interaction,
    run_section_9_numerical,
)


def test_section_4_binary():
    with tempfile.TemporaryDirectory() as td:
        result = run_section_4_binary(Path(td))
    assert result["held_out_ok"], result
    assert result["rank9"], result["family"]
    assert result["generalization_ok"], result
    assert result["passed"]


def test_section_7_interaction():
    with tempfile.TemporaryDirectory() as td:
        result = run_section_7_interaction(Path(td))
    assert result["degree1_conflict_ch3"], result
    assert result["ab_prediction_ok"], result
    assert result["passed"], result


def test_section_9_numerical():
    result = run_section_9_numerical()
    assert result["y3x_ok"]
    assert result["affine2_ok"]
    assert result["compose_inverse_ok"], result
    assert result["passed"]
