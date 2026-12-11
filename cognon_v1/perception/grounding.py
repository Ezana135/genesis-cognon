"""Connect tracked entities to the numerical learner for motion prediction."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence

from ..core.learner import LearningKernel
from .tracking import Tracker


class VisualGrounder:
    def __init__(self, kernel: LearningKernel | None = None) -> None:
        self.tracker = Tracker()
        self.kernel = kernel or LearningKernel(state_dim=2, action_dim=2)
        self.domain = "visual_motion"
        self._obs_n = 0
        # Per-entity last action association: we learn global action->delta from matched tracks

    def observe_transition(
        self,
        frame_before,
        action: Sequence[int],
        frame_after,
    ) -> dict[str, Any]:
        self.tracker.observe(frame_before)
        before_ents = {eid: (e.position_x, e.position_y, e.shape_signature) for eid, e in self.tracker.entities.items()}
        events = self.tracker.observe(frame_after)
        reports = []
        if self.tracker.ambiguous:
            return {"status": "ambiguous_identity", "events": events}

        for eid, e in self.tracker.entities.items():
            if eid not in before_ents:
                continue
            bx, by, sig = before_ents[eid]
            dx = e.position_x - bx
            dy = e.position_y - by
            self._obs_n += 1
            oid = f"vis-{self._obs_n}"
            # inputs: px, py, a0, a1  -> outputs dx, dy
            # Use relative learning on deltas vs actions only for affine discovery:
            # inputs a0, a1 -> dx, dy (position-independent motion)
            r = self.kernel.learn_rational_pairs(
                f"{self.domain}:{sig}",
                [action[0], action[1]],
                [dx, dy],
                oid,
                degree=1,
            )
            reports.append({"entity": eid, "dx": dx, "dy": dy, "learn": r})
        return {"status": "ok", "events": events, "reports": reports}

    def predict_deltas(self, signature: tuple, action: Sequence[int]) -> dict[str, Any]:
        return self.kernel.predict_rational(
            f"{self.domain}:{signature}",
            [action[0], action[1]],
            degree=1,
        )

    def predict_frame(self, current_frame, action: Sequence[int], background: int = 0) -> dict[str, Any]:
        from .frames import extract_groups

        groups = extract_groups(current_frame, background=background)
        # Ambiguity if duplicate signatures in one frame
        sigs = [g["signature"] for g in groups]
        if len(sigs) != len(set(sigs)):
            return {"status": "ambiguous_identity"}
        h = len(current_frame)
        w = len(current_frame[0])
        pred = [[background for _ in range(w)] for _ in range(h)]
        for g in groups:
            p = self.predict_deltas(g["signature"], action)
            if p.get("status") != "entailed_within_model":
                return {"status": "underdetermined", "signature": g["signature"], "detail": p}
            dx, dy = int(p["output"][0]), int(p["output"][1])
            nx, ny = g["min_x"] + dx, g["min_y"] + dy
            for sx, sy in g["signature"]:
                x, y = nx + sx, ny + sy
                if not (0 <= x < w and 0 <= y < h):
                    return {"status": "out_of_frame"}
                if pred[y][x] != background:
                    return {"status": "overlap"}
                pred[y][x] = int(g.get("value") or 1)
        return {"status": "ok", "frame": pred}
