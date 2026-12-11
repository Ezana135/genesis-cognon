"""Evaluation metrics for Cognon V1."""

from __future__ import annotations

import resource
import time
from typing import Sequence


def exact_match(pred: Sequence, actual: Sequence) -> bool:
    return list(pred) == list(actual)


def hamming(pred: Sequence[int], actual: Sequence[int]) -> int:
    return sum(int(p) != int(a) for p, a in zip(pred, actual))


def brier(prob: float, outcome: int) -> float:
    return (float(prob) - float(outcome)) ** 2


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux KiB
    import sys

    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.ms = (time.perf_counter() - self.t0) * 1000
