"""The final result of a completed synthesis run for a SynthesisTask.

Feature-specific results subclass this to add their own fields -- e.g. paynt.dt.result.DtResult adds the synthesized tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import paynt.parameter_space.parameter_space
    import paynt.specification.bounds


@dataclass
class Result:
    success: bool
    # the achieved optimum, or None if the specification has no optimality objective
    value: float | None = None
    # the winning parameter assignment, or None if none was found
    assignment: paynt.parameter_space.parameter_space.ParameterSpace | None = None
    # the choices of the underlying MDP the solution stands for, as a mask (a stormpy BitVector), or None if there is no assignment
    selected_choices: Any = None
    # sound mode (--sound): the designs left undecided, as parameter spaces; without an assignment, the answer is unknown if there are any
    undecided: list[paynt.parameter_space.parameter_space.ParameterSpace] = field(default_factory=list)
    # what stopped the search before it finished ("the time limit", "the memory limit", "SIGINT", ...), None if it finished: then a failure means unknown
    # rather than infeasible, and value is the best found so far, not proven optimal
    stopped_by: str | None = None
    # with an objective: the bounds known on the optimum, None where unknown, or None if nothing is known (as exact as model checking: sound only in sound
    # mode); without an optimality epsilon, a finished search has both at the optimum
    optimum_bounds: paynt.specification.bounds.Bounds | None = None
