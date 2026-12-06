"""Storm's bounds on the value of a model checking result, and whether they certify a verdict drawn from the value.

With a value, Storm reports a sound lower and upper bound on the actual value wherever its solution method establishes one (Storm PRs #1031 and #1066).
Optimistic value iteration, which PAYNT uses for MDPs, gives a lower bound always and an upper bound once it has converged, so a check stopped by the iteration
cap (Property.max_minmax_iterations) has a lower bound only. Storm's default solver for Markov chains gives none.

A verdict (a value compared with a threshold) is certified if every value within the bounds gives the same verdict.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class Uncertainty(enum.Enum):
    """Why the bounds do not certify a verdict."""

    CAP = "iteration cap"
    PRECISION = "within precision"
    NO_BOUNDS = "no bounds from the solver"


@dataclass(frozen=True)
class Bounds:
    """Sound bounds on a value, None where unknown."""

    lower: Any = None
    upper: Any = None
    # whether value iteration stopped at the iteration cap before it converged
    stopped_by_cap: bool = False

    @classmethod
    def read(cls, result: Any, state: int, stopped_by_cap: bool = False) -> Bounds:
        """The bounds that a quantitative stormpy result gives the value of state."""
        return cls(result.get_lower_bound(state), result.get_upper_bound(state), stopped_by_cap)

    def scaled(self, factor: Any) -> Bounds:
        """The bounds on the value times factor, which is positive."""
        lower = None if self.lower is None else self.lower * factor
        upper = None if self.upper is None else self.upper * factor
        return Bounds(lower, upper, self.stopped_by_cap)

    def certify(self, decision: bool, compare: Callable[[Any], bool], increasing: bool) -> bool:
        """Whether every value within the bounds gives decision.

        :param compare: the comparison with a threshold that decision is drawn from
        :param increasing: whether compare, once it holds for a value, holds for every larger one (else for every smaller one)
        """
        # compare is monotone, so only the bound on the side where it could change decides
        bound = self.lower if decision == increasing else self.upper
        return bound is not None and compare(bound) == decision

    def uncertainty(self, precision: float) -> Uncertainty:
        """Why the bounds fail to certify a verdict.

        :param precision: the model checking precision, relative or absolute
        """
        if self.within_precision(precision):
            return Uncertainty.PRECISION
        if self.stopped_by_cap:
            return Uncertainty.CAP
        return Uncertainty.NO_BOUNDS

    def within_precision(self, precision: float) -> bool:
        """Whether both bounds are known and as close as a converged solver leaves them: twice the precision apart, relative to the value if it is large."""
        if self.lower is None or self.upper is None:
            return False
        lower, upper = float(self.lower), float(self.upper)
        return upper - lower <= 2 * precision * max(1.0, abs(lower), abs(upper)) * (1 + 1e-6)
