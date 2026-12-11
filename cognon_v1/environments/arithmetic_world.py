"""Hidden numerical function environments."""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Sequence


class AffineWorld:
    def __init__(self, fn: Callable[..., Fraction] | None = None) -> None:
        self.fn = fn or (lambda x: Fraction(3) * Fraction(x))

    def observe(self, *inputs) -> Fraction:
        return Fraction(self.fn(*[Fraction(x) for x in inputs]))


def make_affine_1d(w: Fraction | int, b: Fraction | int = 0) -> AffineWorld:
    ww, bb = Fraction(w), Fraction(b)
    return AffineWorld(lambda x: bb + ww * Fraction(x))


def make_affine_2d(b, wx, wz) -> AffineWorld:
    bb, a, c = Fraction(b), Fraction(wx), Fraction(wz)
    return AffineWorld(lambda x, z: bb + a * Fraction(x) + c * Fraction(z))


class QuadraticWorld:
    def __init__(self, coeffs: dict[tuple[int, ...], Fraction]) -> None:
        """coeffs maps exponent tuples to coefficients, e.g. {(0,): b, (1,): w, (2,): q} for b+wx+qx^2."""
        self.coeffs = {k: Fraction(v) for k, v in coeffs.items()}

    def observe(self, *inputs: Sequence) -> Fraction:
        xs = [Fraction(x) for x in inputs]
        total = Fraction(0)
        for exps, coef in self.coeffs.items():
            term = Fraction(1)
            for i, e in enumerate(exps):
                term *= xs[i] ** e
            total += coef * term
        return total
