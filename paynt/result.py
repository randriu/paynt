"""The final result of a completed synthesis run for a SynthesisTask.

Feature-specific results subclass this to add their own fields -- e.g. paynt.dt.result.DtResult adds the synthesized tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import paynt
import paynt.utils.export

if TYPE_CHECKING:
    import graphviz

    import paynt.colored_mdp
    import paynt.parameter_space.parameter_space
    import paynt.pomdp.fsc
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
    # the FSC of a solution for a POMDP
    fsc: paynt.pomdp.fsc.FscFactored | None = None
    # the colored MDP of assignment
    colored_mdp: paynt.colored_mdp.ColoredMdp | None = field(default=None, repr=False)
    # the properties the run was for, set by paynt.task.runs_on_specification_copy
    specification: list[str] = field(default_factory=list)

    def _forall_values(self) -> dict[str, Any]:
        """The values of each parameter that the solution works for all values of (ColoredMdp.forall_parameters)."""
        if self.colored_mdp is None:
            return {}
        values = list(self.colored_mdp.parameter_space.to_dict().items())
        return dict(values[parameter] for parameter in self.colored_mdp.forall_parameters)

    def solution_to_json(self) -> dict[str, Any]:
        """The solution, if there is one: the rules of a controller, the policy for a family, or else the value of each parameter; to be overridden."""
        if self.fsc is not None:
            return {"fsc": {"nodes": self.fsc.num_nodes, "rules": self.fsc.rules()}}
        if self.assignment is None:
            return {}
        if self.colored_mdp is not None:
            import paynt.mdp_family.robust

            policy = paynt.mdp_family.robust.policy_of_assignment(self.colored_mdp, self.assignment)
            if policy is not None:
                return {"policy": paynt.utils.export.policy_rules(policy)}
        forall = self._forall_values()
        return {"assignment": {name: value for name, value in self.assignment.to_dict().items() if name not in forall}}

    def to_json(self) -> dict[str, Any]:
        """The result by the names of the model, ready for json.dump."""
        number = paynt.utils.export.number
        bounds = self.optimum_bounds
        forall = self._forall_values()
        return {
            "paynt": paynt.version(),
            "specification": self.specification,
            "success": self.success,
            "value": number(self.value),
            "optimum_bounds": None if bounds is None else {"lower": number(bounds.lower), "upper": number(bounds.upper)},
            "stopped_by": self.stopped_by,
            "undecided_designs": len(self.undecided) > 0,
            **({"for_all": forall} if forall else {}),
            **self.solution_to_json(),
        }

    def to_graphviz(self) -> graphviz.Digraph | None:
        """A picture of the solution, None if there is nothing to draw; to be overridden."""
        return None if self.fsc is None else self.fsc.to_graphviz()

    def to_text(self) -> str | None:
        """The solution as text, None if it has no such form; to be overridden."""
        return None

    def export(self, filename_base: str) -> list[str]:
        """Write the result to files: <base>.json, its picture to <base>.dot and <base>.png, and its text to <base>.txt, if it has them.

        :returns: the files written
        """
        return paynt.utils.export.export_result(self, filename_base)
