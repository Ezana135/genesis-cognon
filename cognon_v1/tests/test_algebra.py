"""Algebra verification against exhaustive enumeration on small systems."""

from __future__ import annotations

import itertools
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))  # experiments/

from cognon_v1.core.algebra import (  # noqa: E402
    insert_equation,
    insert_rational_equation,
    pack_bits,
    predict_delta,
    predict_rational,
    rank,
    unpack_bits,
)


def test_pack_unpack():
    vals = [1, 0, 1, 1, 0]
    m = pack_bits(vals)
    assert unpack_bits(m, 5) == vals


def test_gf2_random_systems():
    rng = random.Random(0)
    for n_feat, n_out in [(4, 2), (5, 3), (6, 1)]:
        true_w = [rng.randint(0, 1) for _ in range(n_feat * n_out)]
        # For simplicity one output channel: true coefficients
        coeffs = [rng.randint(0, 1) for _ in range(n_feat)]
        basis = {}
        seen_rank = 0
        for _ in range(n_feat + 3):
            feats = [rng.randint(0, 1) for _ in range(n_feat)]
            # force constant feature often on
            feats[0] = 1
            y = 0
            for i, (f, w) in enumerate(zip(feats, coeffs)):
                y ^= f & w
            res = insert_equation(basis, pack_bits(feats), y, f"o{_}")
            if res["status"] == "new_constraint":
                seen_rank += 1
            assert res["status"] != "contradiction"
        assert rank(basis) == seen_rank
        # Exhaustive check: every assignment consistent with equations?
        # Predict random queries in span
        for _ in range(20):
            feats = [rng.randint(0, 1) for _ in range(n_feat)]
            feats[0] = 1
            pred = predict_delta(basis, pack_bits(feats))
            true_y = 0
            for f, w in zip(feats, coeffs):
                true_y ^= f & w
            if pred["status"] == "entailed_within_model":
                assert pred["output_mask"] == true_y


def test_redundant_does_not_increase_rank():
    basis = {}
    feats = [1, 1, 0]
    y = 1
    r1 = insert_equation(basis, pack_bits(feats), y, "a")
    assert r1["status"] == "new_constraint"
    r0 = rank(basis)
    r2 = insert_equation(basis, pack_bits(feats), y, "b")
    assert r2["status"] == "redundant"
    assert rank(basis) == r0


def test_contradiction_detected():
    basis = {}
    insert_equation(basis, pack_bits([1, 0]), 1, "a")
    res = insert_equation(basis, pack_bits([1, 0]), 0, "b")
    assert res["status"] == "contradiction"


def test_underdetermined_not_zero():
    basis = {}
    insert_equation(basis, pack_bits([1, 0, 0]), 1, "a")  # const = 1 for out
    # query with free bit
    pred = predict_delta(basis, pack_bits([1, 1, 0]))
    assert pred["status"] == "underdetermined"


def test_rational_affine():
    basis = {}
    insert_rational_equation(basis, [1, 1], [3], "a")  # b + w = 3
    insert_rational_equation(basis, [1, 2], [6], "b")  # b + 2w = 6
    pred = predict_rational(basis, [1, 17])
    assert pred["status"] == "entailed_within_model"
    assert pred["output"][0] == Fraction(51)


def test_exhaustive_small_oracle():
    # 3 features, enumerate all w; learn from random eqs; compare
    rng = random.Random(1)
    n = 3
    for true in itertools.product([0, 1], repeat=n):
        basis = {}
        for i, feats in enumerate(itertools.product([0, 1], repeat=n)):
            if i > 4:
                break
            y = 0
            for f, w in zip(feats, true):
                y ^= f & w
            insert_equation(basis, pack_bits(feats), y, f"e{i}")
        for feats in itertools.product([0, 1], repeat=n):
            pred = predict_delta(basis, pack_bits(feats))
            y = 0
            for f, w in zip(feats, true):
                y ^= f & w
            if pred["status"] == "entailed_within_model":
                assert pred["output_mask"] == y
