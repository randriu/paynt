"""Infinity in exact synthesis.

Storm gives an exact value as a stormpy.Rational, and an infinite one (the expected reward of a state that does not surely reach the target) as the float inf,
which a stormpy.Rational cannot be compared with. In exact mode, an infinite value is an Infinity instead.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any

import stormpy


class Infinity(float):
    """The float inf (or -inf) that is also larger (smaller) than every stormpy.Rational."""

    def __new__(cls, negative: bool = False) -> Infinity:
        return super().__new__(cls, "-inf" if negative else "inf")

    def _compare(self, other: Any, compare: Callable[[Any, Any], bool]) -> bool:
        if isinstance(other, stormpy.Rational):
            # a finite number, which compares with an infinity like any other
            other = 0
        return compare(float(self), other)

    def __lt__(self, other: Any) -> bool:
        return self._compare(other, operator.lt)

    def __le__(self, other: Any) -> bool:
        return self._compare(other, operator.le)

    def __gt__(self, other: Any) -> bool:
        return self._compare(other, operator.gt)

    def __ge__(self, other: Any) -> bool:
        return self._compare(other, operator.ge)

    def __eq__(self, other: object) -> bool:
        return self._compare(other, operator.eq)

    def __ne__(self, other: object) -> bool:
        return self._compare(other, operator.ne)

    __hash__ = float.__hash__


def exact_value(value: Any) -> Any:
    """A value that Storm computed in exact mode, an infinite one as an Infinity."""
    if isinstance(value, float) and math.isinf(value):
        return Infinity(negative=value < 0)
    return value
