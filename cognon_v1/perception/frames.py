"""Spatial pattern extraction from numerical frames."""

from __future__ import annotations

from collections import deque
from typing import Sequence


def extract_groups(frame: Sequence[Sequence[int]], background: int = 0) -> list[dict]:
    h = len(frame)
    w = len(frame[0]) if h else 0
    seen = [[False] * w for _ in range(h)]
    groups = []

    def neighbors(x, y):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                yield nx, ny

    for y in range(h):
        for x in range(w):
            if seen[y][x] or frame[y][x] == background:
                continue
            value = frame[y][x]
            q = deque([(x, y)])
            seen[y][x] = True
            cells = []
            while q:
                cx, cy = q.popleft()
                cells.append((cx, cy))
                for nx, ny in neighbors(cx, cy):
                    if not seen[ny][nx] and frame[ny][nx] != background:
                        # same connected component regardless of value for connectedness prior
                        seen[ny][nx] = True
                        q.append((nx, ny))
            xs = [c[0] for c in cells]
            ys = [c[1] for c in cells]
            min_x, min_y = min(xs), min(ys)
            norm = tuple(sorted((cx - min_x, cy - min_y) for cx, cy in cells))
            groups.append(
                {
                    "cells": cells,
                    "min_x": min_x,
                    "min_y": min_y,
                    "signature": norm,
                    "value": value,
                    "size": len(cells),
                }
            )
    return groups
