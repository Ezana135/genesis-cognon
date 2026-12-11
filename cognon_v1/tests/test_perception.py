from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from cognon_v1.evaluation.experiments import run_section_13_visual  # noqa: E402
from cognon_v1.perception.frames import extract_groups  # noqa: E402


def test_pattern_normalization():
    frame = [[0] * 16 for _ in range(16)]
    frame[7][5] = 1
    frame[8][5] = 1
    frame[8][6] = 1
    groups = extract_groups(frame)
    assert len(groups) == 1
    assert groups[0]["signature"] == ((0, 0), (0, 1), (1, 1))


def test_visual_prediction():
    result = run_section_13_visual()
    assert result["passed"], result
