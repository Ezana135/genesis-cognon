from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.evaluation.experiments import run_transfer_comparison  # noqa: E402


def test_transfer_advantage():
    result = run_transfer_comparison()
    assert result["transfer_advantage"], result
    assert result["passed"]
