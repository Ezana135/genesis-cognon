"""Feature construction for binary and numerical hypothesis families."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence


def validate_binary(values: Sequence[int], size: int, name: str) -> list[int]:
    if len(values) != size:
        raise ValueError(f"{name}: expected length {size}, got {len(values)}")
    out: list[int] = []
    for i, v in enumerate(values):
        iv = int(v)
        if iv not in (0, 1):
            raise ValueError(f"{name}[{i}] must be 0 or 1, got {v}")
        out.append(iv)
    return out


def combine_za(state: Sequence[int], action: Sequence[int]) -> list[int]:
    """z = [x0..x5, a0, a1] for the initial binary environment."""
    return list(state) + list(action)


def binary_features(z: Sequence[int], degree: int = 1) -> list[int]:
    """
    Build phi_d(z) over GF(2).

    degree 1: [1, z0..z7] -> 9 features
    degree 2: + all distinct pairwise products -> 37 features
    degree 3: + all distinct triple products -> 93 features
    """
    if degree < 1 or degree > 3:
        raise ValueError("binary feature degree must be 1..3 for this experiment")
    z = [int(v) & 1 for v in z]
    d = len(z)
    feats: list[int] = [1]
    feats.extend(z)
    if degree >= 2:
        for i, j in combinations(range(d), 2):
            feats.append(z[i] & z[j])
    if degree >= 3:
        for i, j, k in combinations(range(d), 3):
            feats.append(z[i] & z[j] & z[k])
    return feats


def binary_feature_count(n_vars: int, degree: int) -> int:
    if degree < 1 or degree > 3:
        raise ValueError("degree must be 1..3")
    count = 1 + n_vars
    if degree >= 2:
        count += n_vars * (n_vars - 1) // 2
    if degree >= 3:
        count += n_vars * (n_vars - 1) * (n_vars - 2) // 6
    return count


def binary_feature_names(n_vars: int, degree: int) -> list[str]:
    names = ["1"] + [f"z{i}" for i in range(n_vars)]
    if degree >= 2:
        for i, j in combinations(range(n_vars), 2):
            names.append(f"z{i}*z{j}")
    if degree >= 3:
        for i, j, k in combinations(range(n_vars), 3):
            names.append(f"z{i}*z{j}*z{k}")
    return names


def numerical_features(inputs: Sequence, degree: int = 1) -> list:
    """Affine (degree 1) or quadratic (degree 2) numerical features using exact values."""
    from fractions import Fraction

    zs = [Fraction(v) for v in inputs]
    d = len(zs)
    feats: list = [Fraction(1)]
    feats.extend(zs)
    if degree >= 2:
        for i in range(d):
            for j in range(i, d):
                feats.append(zs[i] * zs[j])
    if degree > 2:
        raise ValueError("numerical features currently support degree 1..2")
    return feats


def numerical_feature_count(n_vars: int, degree: int) -> int:
    if degree == 1:
        return 1 + n_vars
    if degree == 2:
        return 1 + n_vars + n_vars * (n_vars + 1) // 2
    raise ValueError("numerical degree must be 1 or 2")
