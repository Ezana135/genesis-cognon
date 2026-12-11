"""Baseline predictors for comparison."""

from __future__ import annotations

from typing import Sequence


class NoChangePredictor:
    def predict(self, state_before: Sequence[int], action: Sequence[int]) -> list[int]:
        return list(state_before)


class MemorizationPredictor:
    def __init__(self) -> None:
        self.memory: dict[tuple, list[int]] = {}

    def learn(self, state_before, action, state_after) -> None:
        key = (tuple(state_before), tuple(action))
        self.memory[key] = list(state_after)

    def predict(self, state_before, action):
        key = (tuple(state_before), tuple(action))
        if key in self.memory:
            return {"status": "hit", "predicted_after": self.memory[key]}
        return {"status": "miss"}
