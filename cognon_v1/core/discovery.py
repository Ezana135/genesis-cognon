"""Compatibility facade over the shared bounded numeric program search."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence

from .expr_search import (
    MAX_CANDIDATES, MAX_SECONDS, Candidate as SearchCandidate,
    enumerate_with_library, fit_observations, discover,
)

MAX_DEPTH = 6


@dataclass
class Candidate:
    ast: dict
    depth: int
    cost: int
    score: float | None = None


def enumerate_expressions(var_names: Sequence[str], *, constants=(0, 1, 2, 3),
                          max_depth=MAX_DEPTH, max_candidates=MAX_CANDIDATES,
                          max_seconds=MAX_SECONDS):
    candidates, meta = enumerate_with_library(var_names, constants=constants,
        max_depth=max_depth, max_candidates=max_candidates, max_seconds=max_seconds,
        allow_library=False)
    return [Candidate(c.ast,c.depth,int(c.desc_cost)) for c in candidates], meta


def fit_candidates(candidates, observations, *, max_keep=50):
    converted = [SearchCandidate(c.ast,c.depth,float(c.cost)) for c in candidates]
    fits = fit_observations(converted, observations, max_keep=max_keep)
    return [Candidate(c.ast,c.depth,int(c.desc_cost),c.score) for c in fits]


def discover_rational(observations, var_names) -> dict[str, Any]:
    return discover(observations, var_names, allow_library=False,
                    max_depth=MAX_DEPTH, max_candidates=MAX_CANDIDATES,
                    max_seconds=MAX_SECONDS)
