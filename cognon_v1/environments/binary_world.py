"""Controlled binary toggle environments (evaluator-held transition rules)."""

from __future__ import annotations

from typing import Sequence


class BinaryToggleWorld:
    """
    Hidden independent action effects over 6 binary channels.
    Learner is not given the transition function.
    """

    def __init__(self, action_masks: dict[str, tuple[int, ...]] | None = None) -> None:
        # default: Action A / Action B from Section 4.3
        self.action_masks = action_masks or {
            "A": (1, 0, 1, 0, 0, 0),  # 101000
            "B": (0, 1, 0, 0, 1, 1),  # 010011
        }
        self.state = [0, 0, 0, 0, 0, 0]

    def reset(self, state: Sequence[int] | None = None) -> list[int]:
        self.state = list(state) if state is not None else [0, 0, 0, 0, 0, 0]
        return list(self.state)

    def step(self, action: Sequence[int]) -> tuple[list[int], list[int]]:
        a0, a1 = int(action[0]), int(action[1])
        before = list(self.state)
        delta = [0] * 6
        if a0:
            delta = [d ^ m for d, m in zip(delta, self.action_masks["A"])]
        if a1:
            delta = [d ^ m for d, m in zip(delta, self.action_masks["B"])]
        after = [s ^ d for s, d in zip(before, delta)]
        self.state = after
        return before, after


class InteractionWorld(BinaryToggleWorld):
    """
    Same as BinaryToggleWorld, but a0 AND a1 also flips channel 3.
    Section 7.1.
    """

    def step(self, action: Sequence[int]) -> tuple[list[int], list[int]]:
        a0, a1 = int(action[0]), int(action[1])
        before = list(self.state)
        delta = [0] * 6
        if a0:
            delta = [d ^ m for d, m in zip(delta, self.action_masks["A"])]
        if a1:
            delta = [d ^ m for d, m in zip(delta, self.action_masks["B"])]
        if a0 and a1:
            delta[3] ^= 1
        after = [s ^ d for s, d in zip(before, delta)]
        self.state = after
        return before, after


def bits_from_str(s: str) -> list[int]:
    return [int(c) for c in s.replace(" ", "")]
