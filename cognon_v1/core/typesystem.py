"""Typed values for the general Cognon graph. Unknown ≠ zero."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union


class Unknown:
    """Explicit unresolved value — never coerce to 0."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNKNOWN"

    def __bool__(self) -> bool:
        raise TypeError("Unknown has no boolean truth value")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Unknown)

    def __hash__(self) -> int:
        return hash("UNKNOWN")


UNKNOWN = Unknown()

TypeName = str  # "bool" | "int" | "rational" | "seq" | "binding" | "any"


@dataclass(frozen=True)
class TypedValue:
    type: TypeName
    value: Any  # may be UNKNOWN

    @property
    def known(self) -> bool:
        return not isinstance(self.value, Unknown)

    def as_fraction(self) -> Fraction | Unknown:
        if isinstance(self.value, Unknown):
            return UNKNOWN
        return Fraction(self.value)


def tv_bool(v: int | bool | Unknown) -> TypedValue:
    if isinstance(v, Unknown):
        return TypedValue("bool", UNKNOWN)
    return TypedValue("bool", int(bool(v)) & 1)


def tv_num(v: Any) -> TypedValue:
    if isinstance(v, Unknown):
        return TypedValue("rational", UNKNOWN)
    return TypedValue("rational", Fraction(v))


COMPATIBLE = {
    ("bool", "bool"),
    ("int", "int"),
    ("rational", "rational"),
    ("rational", "int"),
    ("int", "rational"),
    ("any", "any"),
    ("seq", "seq"),
    ("binding", "binding"),
}


def types_compatible(a: TypeName, b: TypeName) -> bool:
    if a == "any" or b == "any":
        return True
    return (a, b) in COMPATIBLE or a == b
