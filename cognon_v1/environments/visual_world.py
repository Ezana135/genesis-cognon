"""16x16 numerical frame environment with two movable connected shapes."""

from __future__ import annotations

from typing import Sequence


H, W = 16, 16
BACKGROUND = 0


SHAPE_A = ((0, 0), (0, 1), (1, 1))  # L tromino
SHAPE_B = ((0, 0), (1, 0), (1, 1), (2, 0))  # T-ish


class VisualWorld:
    def __init__(self) -> None:
        self.pos_a = [2, 2]
        self.pos_b = [8, 8]
        # Hidden motion: a0 moves A by (+1,0); a1 moves B by (0,+1)
        self._rules = {
            "A": (1, 0),
            "B": (0, 1),
        }

    def reset(self) -> list[list[int]]:
        self.pos_a = [2, 2]
        self.pos_b = [8, 8]
        return self.render()

    def render(self) -> list[list[int]]:
        frame = [[BACKGROUND for _ in range(W)] for _ in range(H)]
        self._stamp(frame, SHAPE_A, self.pos_a, value=1)
        self._stamp(frame, SHAPE_B, self.pos_b, value=2)
        return frame

    def _stamp(self, frame, shape, pos, value: int) -> None:
        x0, y0 = pos
        for dx, dy in shape:
            x, y = x0 + dx, y0 + dy
            if 0 <= x < W and 0 <= y < H:
                frame[y][x] = value

    def step(self, action: Sequence[int]) -> tuple[list[list[int]], list[list[int]]]:
        before = self.render()
        a0, a1 = int(action[0]), int(action[1])
        if a0:
            self.pos_a[0] += self._rules["A"][0]
            self.pos_a[1] += self._rules["A"][1]
        if a1:
            self.pos_b[0] += self._rules["B"][0]
            self.pos_b[1] += self._rules["B"][1]
        after = self.render()
        return before, after

    def flat(self, frame: list[list[int]] | None = None) -> list[int]:
        f = frame if frame is not None else self.render()
        return [pix for row in f for pix in row]
