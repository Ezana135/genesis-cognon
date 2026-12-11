"""Shared learning kernel: constraint elimination across hypothesis families."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

from .algebra import (
    BasisRow,
    RationalBasisRow,
    insert_equation,
    insert_rational_equation,
    pack_bits,
    predict_delta,
    predict_rational,
    rank,
    remaining_possibilities,
    unpack_bits,
    xor_delta,
)
from .features import (
    binary_feature_count,
    binary_features,
    combine_za,
    numerical_feature_count,
    numerical_features,
    validate_binary,
)
from .observation import Observation


@dataclass
class HypothesisFamily:
    field: str  # "gf2" | "rational"
    degree: int
    n_inputs: int
    n_outputs: int
    basis: dict[int, Any] = field(default_factory=dict)
    conflict_mask: int = 0  # bit i set => output i inconsistent in this family
    conflict_evidence: set[str] = field(default_factory=set)
    observation_ids: list[str] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        if self.field == "gf2":
            return binary_feature_count(self.n_inputs, self.degree)
        return numerical_feature_count(self.n_inputs, self.degree)

    def status_for_output(self, j: int) -> str:
        if self.field == "gf2" and (self.conflict_mask >> j) & 1:
            return "inconsistent"
        r = rank(self.basis)
        if r >= self.n_features:
            return "identified"
        if r == 0:
            return "unknown"
        return "underdetermined"


class LearningKernel:
    """One shared learning kernel for all domains/fields."""

    def __init__(
        self,
        *,
        state_dim: int = 6,
        action_dim: int = 2,
        max_degree: int = 3,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_z = state_dim + action_dim
        self.max_degree = max_degree
        # domain_id -> degree -> HypothesisFamily (gf2)
        self.gf2_families: dict[str, dict[int, HypothesisFamily]] = {}
        # domain_id -> degree -> HypothesisFamily (rational)
        self.rational_families: dict[str, dict[int, HypothesisFamily]] = {}
        self.context_counts: dict[tuple, dict[int, list[int]]] = {}
        # context_key -> output_j -> [n0, n1]

    def _gf2_family(self, domain_id: str, degree: int) -> HypothesisFamily:
        bucket = self.gf2_families.setdefault(domain_id, {})
        if degree not in bucket:
            bucket[degree] = HypothesisFamily(
                field="gf2",
                degree=degree,
                n_inputs=self.n_z,
                n_outputs=self.state_dim,
            )
        return bucket[degree]

    def _rational_family(
        self, domain_id: str, degree: int, n_inputs: int, n_outputs: int
    ) -> HypothesisFamily:
        bucket = self.rational_families.setdefault(domain_id, {})
        key = degree
        if key not in bucket:
            bucket[key] = HypothesisFamily(
                field="rational",
                degree=degree,
                n_inputs=n_inputs,
                n_outputs=n_outputs,
            )
        return bucket[key]

    def learn_binary_observation(self, obs: Observation, degrees: Sequence[int] | None = None) -> dict[str, Any]:
        x = validate_binary(obs.state_before, self.state_dim, "state_before")
        a = validate_binary(obs.action, self.action_dim, "action")
        y = validate_binary(obs.state_after, self.state_dim, "state_after")
        delta = xor_delta(x, y)
        z = combine_za(x, a)
        out_mask = pack_bits(delta)
        degrees = list(degrees or range(1, self.max_degree + 1))
        reports: dict[str, Any] = {"observation_id": obs.id, "delta": delta, "families": {}}

        # noise / context counts
        ctx = (tuple(x), tuple(a))
        per_out = self.context_counts.setdefault(ctx, {j: [0, 0] for j in range(self.state_dim)})
        for j, bit in enumerate(delta):
            per_out[j][bit] += 1

        for deg in degrees:
            fam = self._gf2_family(obs.domain_id, deg)
            feats = binary_features(z, degree=deg)
            feat_mask = pack_bits(feats)
            result = insert_equation(fam.basis, feat_mask, out_mask, obs.id)
            fam.observation_ids.append(obs.id)
            if result["status"] == "contradiction":
                fam.conflict_mask |= int(result["conflicting_outputs"])
                fam.conflict_evidence |= set(result["evidence"])
            reports["families"][deg] = {
                **result,
                "rank": rank(fam.basis),
                "n_features": fam.n_features,
                "remaining": remaining_possibilities(fam.n_features, fam.basis),
                "conflict_mask": fam.conflict_mask,
            }
        return reports

    def predict_binary(
        self,
        domain_id: str,
        state_before: Sequence[int],
        action: Sequence[int],
        *,
        preferred_degree: int | None = None,
    ) -> dict[str, Any]:
        x = validate_binary(state_before, self.state_dim, "state_before")
        a = validate_binary(action, self.action_dim, "action")
        z = combine_za(x, a)

        # Select per-output lowest consistent degree
        predicted = [None] * self.state_dim
        evidence: set[str] = set()
        degrees_used = [None] * self.state_dim
        unresolved = [0] * self.state_dim
        statuses = ["unknown"] * self.state_dim

        degree_order = (
            [preferred_degree]
            if preferred_degree is not None
            else list(range(1, self.max_degree + 1))
        )

        for j in range(self.state_dim):
            chosen = None
            for deg in degree_order:
                fam = self.gf2_families.get(domain_id, {}).get(deg)
                if fam is None:
                    continue
                if (fam.conflict_mask >> j) & 1:
                    continue
                feats = binary_features(z, degree=deg)
                pred = predict_delta(fam.basis, pack_bits(feats))
                if pred["status"] == "entailed_within_model":
                    bit = (pred["output_mask"] >> j) & 1
                    predicted[j] = bit
                    evidence |= set(pred["evidence"])
                    degrees_used[j] = deg
                    statuses[j] = "entailed_within_model"
                    chosen = True
                    break
                if pred["status"] == "underdetermined":
                    unresolved[j] = 1
                    statuses[j] = "underdetermined"
                    # keep searching higher degrees only if preferred not set
                    if preferred_degree is not None:
                        break
            if not chosen:
                # check if all degrees conflict
                all_conflict = True
                for deg in degree_order:
                    fam = self.gf2_families.get(domain_id, {}).get(deg)
                    if fam is None:
                        all_conflict = False
                        break
                    if not ((fam.conflict_mask >> j) & 1):
                        all_conflict = False
                        break
                if all_conflict and domain_id in self.gf2_families:
                    statuses[j] = "inconsistent"

        if any(v is None for v in predicted):
            # probabilistic fallback only for fully observed contexts that are noisy
            ctx = (tuple(x), tuple(a))
            probs = []
            for j in range(self.state_dim):
                if predicted[j] is not None:
                    probs.append(float(predicted[j]))
                    continue
                counts = self.context_counts.get(ctx, {}).get(j)
                if counts and sum(counts) > 0:
                    n0, n1 = counts
                    p = (n1 + 1) / (n0 + n1 + 2)
                    probs.append(p)
                    statuses[j] = "empirical_probability"
                else:
                    probs.append(None)
            return {
                "status": "partial" if any(v is not None for v in predicted) else "underdetermined",
                "predicted_delta": predicted,
                "predicted_after": None,
                "channel_status": statuses,
                "degrees": degrees_used,
                "evidence": sorted(evidence),
                "probabilities": probs,
            }

        after = [xi ^ di for xi, di in zip(x, predicted)]
        return {
            "status": "entailed_within_model",
            "predicted_delta": predicted,
            "predicted_after": after,
            "channel_status": statuses,
            "degrees": degrees_used,
            "evidence": sorted(evidence),
        }

    def select_model_degree(self, domain_id: str, output_j: int) -> int | None:
        for deg in range(1, self.max_degree + 1):
            fam = self.gf2_families.get(domain_id, {}).get(deg)
            if fam is None:
                continue
            if (fam.conflict_mask >> output_j) & 1:
                continue
            return deg
        return None

    def learn_rational_pairs(
        self,
        domain_id: str,
        inputs: Sequence,
        outputs: Sequence,
        observation_id: str,
        *,
        degree: int = 1,
    ) -> dict[str, Any]:
        feats = numerical_features(inputs, degree=degree)
        outs = [Fraction(o) for o in outputs]
        fam = self._rational_family(domain_id, degree, n_inputs=len(inputs), n_outputs=len(outs))
        # Ensure existing rows match output arity
        result = insert_rational_equation(fam.basis, feats, outs, observation_id)
        fam.observation_ids.append(observation_id)
        if result["status"] == "contradiction":
            # mark all outputs conflicted via conflict_mask bits
            fam.conflict_mask = (1 << len(outs)) - 1
            fam.conflict_evidence |= set(result.get("evidence") or [])
        return {
            **result,
            "rank": rank(fam.basis),
            "n_features": fam.n_features,
        }

    def predict_rational(
        self,
        domain_id: str,
        inputs: Sequence,
        *,
        degree: int = 1,
    ) -> dict[str, Any]:
        fam = self.rational_families.get(domain_id, {}).get(degree)
        if fam is None or not fam.basis:
            return {"status": "underdetermined"}
        if fam.conflict_mask:
            return {"status": "inconsistent", "conflict_mask": fam.conflict_mask}
        feats = numerical_features(inputs, degree=degree)
        pred = predict_rational(fam.basis, feats)
        if pred["status"] != "entailed_within_model":
            return pred
        return {
            "status": "entailed_within_model",
            "output": [Fraction(x) for x in pred["output"]],
            "evidence": sorted(pred["evidence"]),
        }

    def family_report(self, domain_id: str) -> dict[str, Any]:
        out: dict[str, Any] = {"gf2": {}, "rational": {}}
        for deg, fam in sorted(self.gf2_families.get(domain_id, {}).items()):
            out["gf2"][deg] = {
                "rank": rank(fam.basis),
                "n_features": fam.n_features,
                "remaining": remaining_possibilities(fam.n_features, fam.basis),
                "conflict_mask": fam.conflict_mask,
                "rows": len(fam.basis),
            }
        for deg, fam in sorted(self.rational_families.get(domain_id, {}).items()):
            out["rational"][deg] = {
                "rank": rank(fam.basis),
                "n_features": fam.n_features,
                "conflict_mask": fam.conflict_mask,
                "rows": len(fam.basis),
            }
        return out
