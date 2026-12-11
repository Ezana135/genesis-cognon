"""256x256 virtual canvas with primitive drawing actions."""

from __future__ import annotations

from typing import Any


SIZE = 256


class Canvas:
    def __init__(self) -> None:
        self.w = SIZE
        self.h = SIZE
        self.pixels = [[(0, 0, 0) for _ in range(self.w)] for _ in range(self.h)]
        self.color = (255, 255, 255)
        self.x = 0
        self.y = 0
        self.action_log: list[dict[str, Any]] = []
        self.max_actions = 5000

    def _check(self) -> None:
        if len(self.action_log) >= self.max_actions:
            raise RuntimeError("canvas action budget exceeded")

    def set_colour(self, r: int, g: int, b: int) -> None:
        self._check()
        self.color = (int(r) & 255, int(g) & 255, int(b) & 255)
        self.action_log.append({"op": "SET_COLOUR", "rgb": self.color})

    def move_to(self, x: int, y: int) -> None:
        self._check()
        self.x = max(0, min(self.w - 1, int(x)))
        self.y = max(0, min(self.h - 1, int(y)))
        self.action_log.append({"op": "MOVE_TO", "x": self.x, "y": self.y})

    def _plot(self, x: int, y: int) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            self.pixels[y][x] = self.color

    def line_to(self, x: int, y: int) -> None:
        self._check()
        x1, y1 = self.x, self.y
        x2 = max(0, min(self.w - 1, int(x)))
        y2 = max(0, min(self.h - 1, int(y)))
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        while True:
            self._plot(x1, y1)
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
        self.x, self.y = x2, y2
        self.action_log.append({"op": "LINE_TO", "x": x2, "y": y2})

    def draw_circle(self, x: int, y: int, radius: int) -> None:
        self._check()
        x0, y0, r = int(x), int(y), max(0, int(radius))
        for yy in range(y0 - r, y0 + r + 1):
            for xx in range(x0 - r, x0 + r + 1):
                if (xx - x0) ** 2 + (yy - y0) ** 2 <= r * r:
                    self._plot(xx, yy)
        self.action_log.append({"op": "DRAW_CIRCLE", "x": x0, "y": y0, "r": r})

    def draw_rectangle(self, x: int, y: int, width: int, height: int) -> None:
        self._check()
        x0, y0 = int(x), int(y)
        w, h = max(0, int(width)), max(0, int(height))
        for yy in range(y0, y0 + h):
            for xx in range(x0, x0 + w):
                self._plot(xx, yy)
        self.action_log.append({"op": "DRAW_RECTANGLE", "x": x0, "y": y0, "w": w, "h": h})

    def clear(self) -> None:
        self._check()
        self.pixels = [[(0, 0, 0) for _ in range(self.w)] for _ in range(self.h)]
        self.action_log.append({"op": "CLEAR_CANVAS"})

    def as_gray_intensity(self) -> list[list[int]]:
        return [[(r + g + b) // 3 for r, g, b in row] for row in self.pixels]

    def export_ppm(self, path: str) -> None:
        with open(path, "w", encoding="ascii") as f:
            f.write(f"P3\n{self.w} {self.h}\n255\n")
            for row in self.pixels:
                f.write(" ".join(f"{r} {g} {b}" for r, g, b in row) + "\n")
