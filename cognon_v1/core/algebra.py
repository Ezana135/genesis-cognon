"""GF(2) and exact rational constraint algebra for Cognon V1."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Sequence


def pack_bits(values: Sequence[int]) -> int:
    result = 0
    for i, value in enumerate(values):
        iv = int(value)
        if iv not in (0, 1):
            raise ValueError(f"binary value out of schema at index {i}: {value}")
        result |= (iv & 1) << i
    return result


def unpack_bits(value: int, size: int) -> list[int]:
    if value < 0:
        raise ValueError("bitmask must be non-negative")
    return [(value >> i) & 1 for i in range(size)]


@dataclass
class BasisRow:
    feature_mask: int
    output_mask: int
    evidence: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_mask": self.feature_mask,
            "output_mask": self.output_mask,
            "evidence": sorted(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BasisRow":
        return cls(
            feature_mask=int(data["feature_mask"]),
            output_mask=int(data["output_mask"]),
            evidence=set(data.get("evidence") or []),
        )


def insert_equation(
    basis: dict[int, BasisRow],
    feature_mask: int,
    output_mask: int,
    observation_id: str,
) -> dict[str, Any]:
    """Incremental Gaussian elimination over GF(2)."""
    v = int(feature_mask)
    b = int(output_mask)
    evidence: set[str] = {observation_id}

    for pivot in sorted(basis):
        row = basis[pivot]
        if (v >> pivot) & 1:
            v ^= row.feature_mask
            b ^= row.output_mask
            evidence ^= row.evidence

    if v == 0:
        if b != 0:
            return {
                "status": "contradiction",
                "conflicting_outputs": b,
                "evidence": evidence,
            }
        return {"status": "redundant", "evidence": evidence}

    pivot = (v & -v).bit_length() - 1
    basis[pivot] = BasisRow(feature_mask=v, output_mask=b, evidence=evidence)
    return {"status": "new_constraint", "pivot": pivot, "evidence": evidence}


def predict_delta(basis: dict[int, BasisRow], query_mask: int) -> dict[str, Any]:
    """Predict output mask for a query feature vector under the GF(2) basis."""
    q = int(query_mask)
    result = 0
    evidence: set[str] = set()

    for pivot in sorted(basis):
        row = basis[pivot]
        if (q >> pivot) & 1:
            q ^= row.feature_mask
            result ^= row.output_mask
            evidence ^= row.evidence

    if q != 0:
        return {
            "status": "underdetermined",
            "unresolved_features": q,
            "partial_output_mask": result,
            "evidence": evidence,
        }

    return {
        "status": "entailed_within_model",
        "output_mask": result,
        "evidence": evidence,
    }


def rank(basis: dict[int, BasisRow]) -> int:
    return len(basis)


def remaining_possibilities(n_features: int, basis: dict[int, BasisRow]) -> int:
    r = rank(basis)
    if r > n_features:
        return 0
    return 1 << (n_features - r)


def xor_delta(before: Sequence[int], after: Sequence[int]) -> list[int]:
    if len(before) != len(after):
        raise ValueError("before/after length mismatch")
    return [int(a) ^ int(b) for a, b in zip(before, after)]


# --- Exact rational algebra -------------------------------------------------

@dataclass
class RationalBasisRow:
    features: list[Fraction]
    output: list[Fraction]
    evidence: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": [str(f) for f in self.features],
            "output": [str(o) for o in self.output],
            "evidence": sorted(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RationalBasisRow":
        return cls(
            features=[Fraction(x) for x in data["features"]],
            output=[Fraction(x) for x in data["output"]],
            evidence=set(data.get("evidence") or []),
        )


def _as_fractions(values: Sequence) -> list[Fraction]:
    return [Fraction(v) for v in values]


def insert_rational_equation(
    basis: dict[int, RationalBasisRow],
    features: Sequence,
    outputs: Sequence,
    observation_id: str,
) -> dict[str, Any]:
    v = _as_fractions(features)
    b = _as_fractions(outputs)
    evidence: set[str] = {observation_id}
    n = len(v)

    for pivot in sorted(basis):
        row = basis[pivot]
        c = v[pivot]
        if c == 0:
            continue
        for i in range(n):
            v[i] -= c * row.features[i]
        for i in range(len(b)):
            b[i] -= c * row.output[i]
        evidence ^= row.evidence

    pivot = None
    for i, coeff in enumerate(v):
        if coeff != 0:
            pivot = i
            break

    if pivot is None:
        if any(x != 0 for x in b):
            return {
                "status": "contradiction",
                "residual_output": b,
                "evidence": evidence,
            }
        return {"status": "redundant", "evidence": evidence}

    scale = v[pivot]
    v = [x / scale for x in v]
    b = [x / scale for x in b]
    basis[pivot] = RationalBasisRow(features=v, output=b, evidence=evidence)
    return {"status": "new_constraint", "pivot": pivot, "evidence": evidence}


def predict_rational(basis: dict[int, RationalBasisRow], query: Sequence) -> dict[str, Any]:
    q = _as_fractions(query)
    result = [Fraction(0) for _ in (next(iter(basis.values())).output if basis else [])]
    if not basis:
        # unknown output arity — treat as underdetermined empty
        if any(x != 0 for x in q):
            return {"status": "underdetermined", "unresolved_features": q, "evidence": set()}
        return {"status": "entailed_within_model", "output": result, "evidence": set()}

    out_dim = len(next(iter(basis.values())).output)
    result = [Fraction(0)] * out_dim
    evidence: set[str] = set()

    for pivot in sorted(basis):
        row = basis[pivot]
        c = q[pivot]
        if c == 0:
            continue
        for i in range(len(q)):
            q[i] -= c * row.features[i]
        for i in range(out_dim):
            result[i] += c * row.output[i]
        evidence ^= row.evidence

    if any(x != 0 for x in q):
        return {
            "status": "underdetermined",
            "unresolved_features": q,
            "partial_output": result,
            "evidence": evidence,
        }
    return {
        "status": "entailed_within_model",
        "output": result,
        "evidence": evidence,
    }


def rational_rank(basis: dict[int, RationalBasisRow]) -> int:
    return len(basis)


def solve_affine_inverse(
    a: Fraction | int | str,
    b: Fraction | int | str,
    y: Fraction | int | str,
) -> dict[str, Any]:
    """Solve y = a*x + b for x when a != 0."""
    aa = Fraction(a)
    bb = Fraction(b)
    yy = Fraction(y)
    if aa == 0:
        if yy == bb:
            return {"status": "MULTIPLE_SOLUTIONS"}
        return {"status": "INCONSISTENT"}
    x = (yy - bb) / aa
    return {"status": "UNIQUE_SOLUTION", "x": x}
