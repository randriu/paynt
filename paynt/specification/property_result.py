from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


import paynt.utils.numbers
from paynt.specification.bounds import Bounds, Uncertainty
from paynt.specification.property import Property, OptimalityProperty, Specification


class PropertyResult:
    def __init__(self, prop: Property, result: Any, value: Any, sat: bool = False, bounds: Bounds | None = None):
        """:param value: None if there is no value: Storm decided the threshold without computing it, or the value of a conditional property is undefined
            (see paynt.utils.conditional)
        :param sat: without a value, whether the threshold is satisfied (not if the value is undefined)
        :param bounds: Storm's bounds on the value, see paynt.specification.bounds

        In sound mode (Property.sound), a verdict the bounds do not certify is None: undecided.
        """
        self.result = result
        bounds = bounds if bounds is not None else Bounds()
        if prop.use_exact:
            value = paynt.utils.numbers.exact_value(value)
        # only for a Cassandra-derived discounted-reward property, see Property.discount_correction_factor (a float factor, which an exact value would not take)
        if value is not None and prop.discount_factor_correction is not None:
            value = value * prop.discount_correction_factor
            bounds = bounds.scaled(prop.discount_correction_factor)
        self.value = value
        self.bounds = bounds
        self.maximizing = prop.maximizing
        self.sat: bool | None = prop.satisfies_threshold(self.value) if value is not None else sat
        self.improves_optimum: bool | None = None if not isinstance(prop, OptimalityProperty) else prop.improves_optimum(self.value)

        # why the bounds do not certify sat and improves_optimum (None if they do)
        self.sat_uncertainty = self._uncertainty(prop, self.sat, prop.compare_to_threshold)
        self.improves_uncertainty: Uncertainty | None = None
        if isinstance(prop, OptimalityProperty):
            self.improves_uncertainty = self._uncertainty(prop, prop.improves_optimum(self.value), prop.compare_to_optimum)
        if Property.sound:
            if self.sat_uncertainty is not None:
                self.sat = None
            if self.improves_uncertainty is not None:
                self.improves_optimum = None

    @property
    def guaranteed_value(self) -> Any:
        """The value the property is sure to reach: in sound mode the bound on the side away from its goal (the lower one if it maximizes), else the value."""
        if not Property.sound or self.value is None or self.value == math.inf:
            return self.value
        return self.bounds.lower if self.maximizing else self.bounds.upper

    @property
    def optimistic_value(self) -> Any:
        """The best the value can be: in sound mode the bound on the side of the property's goal (infinite if unknown), else the value."""
        if not Property.sound or self.value is None or self.value == math.inf:
            return self.value
        bound = self.bounds.upper if self.maximizing else self.bounds.lower
        if bound is None:
            return math.inf if self.maximizing else -math.inf
        return bound

    def _uncertainty(self, prop: Property, decision: bool, compare: Callable[[Any], bool]) -> Uncertainty | None:
        """Why the bounds do not certify decision, drawn from the value by compare (None if they do)."""
        if self.value is None:
            # an undefined value is decided by graph analysis, a threshold by Storm without a value
            return None if self.result is None else Uncertainty.NO_BOUNDS
        if not prop.result_valid(self.value):
            # an infinite reward is decided by graph analysis
            return None
        if isinstance(prop, OptimalityProperty) and prop.optimum is None:
            # every valid value improves on no optimum, and satisfies the threshold that goes with it
            return None
        if self.bounds.certify(decision, compare, increasing=prop.maximizing):
            return None
        return self.bounds.uncertainty(Property.model_checking_precision)

    def __str__(self) -> str:
        if self.value is not None:
            return str(self.value)
        if self.result is None:
            return "undefined"
        return "satisfied" if self.sat else "violated"


class ConstraintsResult:
    """A list of constraint results.

    Note: some results might be None (not evaluated).
    """

    def __init__(self, results: list[Any]):
        self.results = results
        self.undecided_constraints = [i for i, result in enumerate(results) if result is not None and result.sat is None]

        result_sats = [result.sat for result in results if result is not None]
        if False in result_sats:
            self.sat: bool | None = False
        elif None in result_sats:
            self.sat = None
        else:
            self.sat = True

    def __str__(self) -> str:
        return ",".join([str(result) for result in self.results])


@dataclass
class SpecificationResult:
    constraints_result: ConstraintsResult | None = None
    optimality_result: Any = None

    def __str__(self) -> str:
        parts = []
        if self.constraints_result is not None:
            results = self.constraints_result.results
            parts += [f"constraint {i + 1}: {'not checked' if result is None else result}" for i, result in enumerate(results)]
        if self.optimality_result is not None:
            parts.append(f"objective: {self.optimality_result}")
        return ", ".join(parts)

    def accepting_dtmc(self, specification: Specification) -> tuple[bool | None, Any | None]:
        """Check whether the given specification is satisfied by this result's dtmc.

        :return: (1) whether specification is satisfied (dtmc is accepting), None if that is undecided (sound mode)
        :return: (2) new optimal value associated with the accepting dtmc (can be None if no optimality): the value it is sure to reach
        """
        assert self.constraints_result is not None
        if self.constraints_result.sat is not True:
            # constraints not sat, or undecided
            return self.constraints_result.sat, None

        if self.optimality_result is None:
            # constraints sat and no optimality
            return True, None

        if not self.optimality_result.improves_optimum:
            # constraints sat and optimality not sat, or undecided
            return self.optimality_result.improves_optimum, None

        # constraints sat and optimality sat
        return True, self.optimality_result.guaranteed_value

    def undecided_result(self) -> Any:
        if self.optimality_result is not None and self.optimality_result.can_improve:
            return self.optimality_result
        assert self.constraints_result is not None
        return self.constraints_result.results[self.constraints_result.undecided_constraints[0]]


@dataclass
class MdpPropertyResult:
    prop: Property
    primary: Any = None
    secondary: Any = None
    sat: bool | None = None
    primary_selection: list[list[int]] | None = None
    # AR's heuristics, computed once from the best case (see paynt.synthesizer.synthesizer_ar.expected_visits and option_weights)
    expected_visits: list[float] | None = None
    option_weights: dict[int, dict[int, tuple[float, int]]] | None = None

    @property
    def minimizing(self) -> bool:
        return self.prop.minimizing

    def __str__(self) -> str:
        prim = str(self.primary)
        seco = str(self.secondary)
        if self.minimizing:
            return f"{prim} - {seco}"
        return f"{seco} - {prim}"


@dataclass
class MdpOptimalityResult(MdpPropertyResult):
    improving_assignment: Any = None
    improving_value: Any = None
    can_improve: bool | None = None


@dataclass
class MdpSpecificationResult(SpecificationResult):
    improving_assignment: Any = None
    improving_value: Any = None
    can_improve: bool | None = None

    def undecided_results(self) -> list[Any]:
        """Every still-relevant property result: undecided constraints (ascending index), then optimality if it can still improve.

        Deliberately constraints-first/optimality-last -- the opposite priority from undecided_result()'s single optimality-first pick, which is a different use
        case (Hybrid's priority- node heuristic) and is kept as-is. Used by the multi-constraint AR splitting logic (paper
        https://www.jair.org/index.php/jair/article/view/16593
        Section 3.3) to look at every property that
        could still inform which parameter to split on, not just one.
        """
        cr = self.constraints_result
        assert cr is not None
        results = [cr.results[i] for i in cr.undecided_constraints]
        if self.optimality_result is not None and self.optimality_result.can_improve:
            results.append(self.optimality_result)
        return results

    def evaluate(self, admissible_assignment: Any = None, admissible_value: Any = None) -> None:
        """Decide what the node holds.

        :param admissible_assignment: a design of the node that satisfies the whole specification (with an objective, improves the optimum), if one was found;
            when every design satisfies the constraints, it is the one to return, if one of them is not skipped (see
            paynt.utils.error_handling.DeadlockedDesigns)
        :param admissible_value: its value of the objective
        """
        self.improving_assignment = None
        self.improving_value = None
        self.can_improve = None

        cr = self.constraints_result
        opt = self.optimality_result
        assert cr is not None

        if cr.sat is False:
            self.can_improve = False
            return

        if opt is None:
            if admissible_assignment is not None:
                # one admissible design is all a specification without an objective asks for
                self.improving_assignment = admissible_assignment
                self.can_improve = False
            else:
                # undecided; or every design satisfies every constraint, but the one tried is skipped
                self.can_improve = True
            return

        if opt.improving_assignment is not None:
            # the design of the best case satisfies the constraints: no design of the node does better
            self.improving_assignment = opt.improving_assignment
            self.improving_value = opt.improving_value
        elif admissible_assignment is not None:
            # an admissible design improving the optimum, though better ones may remain
            self.improving_assignment = admissible_assignment
            self.improving_value = admissible_value
        self.can_improve = opt.can_improve
