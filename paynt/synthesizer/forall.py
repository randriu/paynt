"""Universally quantified parameters (ColoredMdp.forall_parameters): the environment of a family of MDPs, the opponent of a game.

A design then fixes only the other parameters, the existential ones, and it is admissible if every value of the universally quantified parameters satisfies the
specification; its value of the objective is the worst over them. The engines search the designs, and decide each one with a ForallChecker.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import math
import re
from collections.abc import Generator, Iterator
from typing import Any

import stormpy

import paynt.colored_mdp
import paynt.parameter_space.parameter_space
import paynt.specification.property
import paynt.specification.property_result
import paynt.synthesizer.statistic
import paynt.task
import paynt.utils.error_handling

import logging

logger = logging.getLogger(__name__)


def select_forall_parameters(colored_mdp: paynt.colored_mdp.ColoredMdp, pattern: str) -> None:
    """Make the parameters whose names match the regular expression pattern (--forall) the universally quantified ones."""
    paynt.utils.error_handling.require_no_opponent(colored_mdp.feature_kind)
    parameter_space = colored_mdp.parameter_space
    regex = re.compile(pattern)
    forall_parameters = [parameter for parameter in range(parameter_space.num_parameters) if regex.search(parameter_space.parameter_name(parameter))]
    if not forall_parameters:
        raise paynt.utils.error_handling.InvalidInputError(f"--forall {pattern!r} matches no parameter")
    colored_mdp.forall_parameters = forall_parameters
    names = [parameter_space.parameter_name(parameter) for parameter in forall_parameters]
    logger.info(f"robust synthesis: {parameter_space.num_parameters - len(forall_parameters)} existential parameters, universally quantified: {names}")


def existential_parameters(colored_mdp: paynt.colored_mdp.ColoredMdp) -> list[int]:
    forall = set(colored_mdp.forall_parameters)
    return [parameter for parameter in range(colored_mdp.parameter_space.num_parameters) if parameter not in forall]


def num_designs(colored_mdp: paynt.colored_mdp.ColoredMdp, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace) -> int:
    """The number of designs of parameter_space: of the values of its existential parameters."""
    count = 1
    for parameter in existential_parameters(colored_mdp):
        count *= parameter_space.parameter_num_options(parameter)
    return count


def designs(
    colored_mdp: paynt.colored_mdp.ColoredMdp, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
) -> Iterator[paynt.parameter_space.parameter_space.ParameterSpace]:
    """Each design of parameter_space, with the universally quantified parameters left as they are in parameter_space."""
    existential = existential_parameters(colored_mdp)
    for values in itertools.product(*[parameter_space.parameter_options(parameter) for parameter in existential]):
        design = parameter_space.copy()
        for parameter, value in zip(existential, values, strict=True):
            design.parameter_set_options(parameter, [value])
        yield design


def pick_design(
    colored_mdp: paynt.colored_mdp.ColoredMdp, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
) -> paynt.parameter_space.parameter_space.ParameterSpace:
    """A design of parameter_space."""
    return next(designs(colored_mdp, parameter_space))


def design_of(
    colored_mdp: paynt.colored_mdp.ColoredMdp,
    assignment: paynt.parameter_space.parameter_space.ParameterSpace,
    parameter_space: paynt.parameter_space.parameter_space.ParameterSpace,
) -> paynt.parameter_space.parameter_space.ParameterSpace:
    """The design that a full assignment of parameter_space belongs to."""
    design = assignment.copy()
    for parameter in colored_mdp.forall_parameters:
        design.parameter_set_options(parameter, parameter_space.parameter_options(parameter))
    return design


def without_forall(colored_mdp: paynt.colored_mdp.ColoredMdp) -> paynt.colored_mdp.ColoredMdp:
    """The same colored MDP with every parameter existential: to search for a value of the universally quantified parameters."""
    plain = copy.copy(colored_mdp)
    plain.forall_parameters = []
    return plain


def reaching_property(prop: paynt.specification.property.Property) -> paynt.specification.property.Property | None:
    """For a reward property, P>=1 [F target] of its target: a member that violates it has an infinite reward, which is not a valid value (see
    Property.result_valid); None for a probability."""
    if not prop.reward:
        return None
    # the target as a label: Storm labels an expression of a property by its text, see ModelIndex.identify_target_states
    reaching = stormpy.parse_properties(f'P>=1 [F "{prop.get_target_label()}"]')[0]
    return paynt.specification.property.Property(reaching, prop.use_exact)


class Stopped(Exception):
    """The search for a member of a design stopped at a limit before it decided the design."""

    def __init__(self, stopped_by: str):
        super().__init__(stopped_by)
        self.stopped_by = stopped_by


@contextlib.contextmanager
def policy_iteration() -> Generator[None]:
    """Solve MDPs by policy iteration, for a check that value iteration stopped at the iteration cap (Property.max_minmax_iterations)."""
    environment = paynt.specification.property.Property.environment
    assert environment is not None, "Property.initialize must be called before model checking"
    solver = environment.solver()
    min_max = solver.min_max()
    method, cap, linear = min_max.method, min_max.maximal_number_of_iterations, solver.get_linear_equation_solver_type()
    min_max.method = stormpy.environments.MinMaxMethod.POLICY_ITERATION
    # it improves the policy far fewer times than value iteration iterates (see SMPMC's ColoredMdpTheory._pi_environment)
    min_max.maximal_number_of_iterations = paynt.specification.property.Property.max_minmax_iterations
    # each policy solved directly (SparseLU, as in sound mode): an iterative solver may not converge on the chains that stopped value iteration either
    solver.set_linear_equation_solver_type(stormpy.environments.EquationSolverType.EIGEN)
    if paynt.specification.property.Property.negative_rewards:
        paynt.specification.property.Property.use_solvers_for_negative_rewards(solver)
    try:
        yield
    finally:
        min_max.method, min_max.maximal_number_of_iterations = method, cap
        solver.set_linear_equation_solver_type(linear)


def check_by_policy_iteration_if_capped(model: Any, prop: paynt.specification.property.Property, alt: bool = False) -> Any:
    """model.model_check_property, again by policy iteration if value iteration stopped at the iteration cap, which can leave a value far off."""
    result = model.model_check_property(prop, alt=alt)
    if result.bounds.stopped_by_cap and not paynt.specification.property.Property.sound:
        with policy_iteration():
            result = model.model_check_property(prop, alt=alt)
    return result


@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """Keep the search for a member of a design from logging what it found: it is part of checking the design."""
    search_logger = logging.getLogger("paynt.synthesizer.synthesizer")
    level = search_logger.level
    search_logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        search_logger.setLevel(level)


class DesignResult:
    """The verdict of a design: each property checked in its worst case over the universally quantified parameters."""

    def __init__(self, result: paynt.specification.property_result.SpecificationResult | None, stuck: Any = None):
        """:param result: the results of the properties, each the worst case; None if the design is stuck
        :param stuck: a value of the universally quantified parameters with which the design reaches a state without a choice, None if there is none
        """
        self.result = result
        self.stuck = stuck
        # the design's MDP, where the choices left are those of the universally quantified parameters; None if each property has its member in `members`
        self.mdp: Any = None
        # property index (the objective's is the number of constraints) -> the property and the result on mdp whose scheduler attains its worst case
        self.worst: dict[int, tuple[paynt.specification.property.Property, Any]] = {}
        # property index -> the member (a full assignment) that attains its worst case
        self.members: dict[int, paynt.parameter_space.parameter_space.ParameterSpace] = {}
        # whether a member that the search found to violate a constraint does not violate it on its own: the design counts as not admissible, though the
        # member is no counterexample
        self.unsettled = False

    def accepting(self, specification: paynt.specification.property.Specification) -> tuple[bool | None, Any]:
        """See SpecificationResult.accepting_dtmc: whether the design is admissible, and its value of the objective if it improves on the optimum."""
        if self.result is None:
            return False, None
        return self.result.accepting_dtmc(specification)


class ForallChecker:
    """Decides a design for every value of the universally quantified parameters.

    If each of them colors the choices of one state only, as in a game where they are the opponent's choices, the design's MDP is checked in the worst case:
    every policy of that MDP is a value of them. Otherwise, as with the environment of a family of MDPs, the worst case of that MDP may be no member at all, so
    AR searches the members of the design instead.
    """

    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        assert colored_mdp.forall_parameters, "a ForallChecker needs universally quantified parameters"
        self.colored_mdp = colored_mdp
        self.task = task
        paynt.utils.error_handling.require_pair_list_coloring(
            colored_mdp.coloring, "universally quantified parameters (robust synthesis)", "use --engine smpmc"
        )
        paynt.utils.error_handling.require_markov_chain_members(colored_mdp)
        state_to_parameters = colored_mdp.coloring.getStateToHoles()
        states_of = dict.fromkeys(colored_mdp.forall_parameters, 0)
        for parameters in state_to_parameters:
            for parameter in parameters:
                if parameter in states_of:
                    states_of[parameter] += 1
        # whether each one colors the choices of one state only
        self.local = all(count <= 1 for count in states_of.values())
        # to search the members of a design
        self.plain = without_forall(colored_mdp)
        # where check counts the models checked
        self.stat: paynt.synthesizer.statistic.Statistic | None = None
        if not self.local:
            paynt.utils.error_handling.require_no_step_bounds(
                task.specification,
                "universally quantified parameters shared by several states (robust synthesis over a family)",
                "each design is checked by searching its members with AR, and " + paynt.utils.error_handling.NO_SCHEDULER_FOR_STEP_BOUNDS,
                "use --engine smpmc",
            )

    def check(
        self,
        design: paynt.parameter_space.parameter_space.ParameterSpace,
        constraint_indices: Any = None,
        short_evaluation: bool = False,
        stat: paynt.synthesizer.statistic.Statistic | None = None,
    ) -> DesignResult:
        """:param stat: where to count the models checked"""
        stuck = self.colored_mdp.find_deadlocked_design(design)
        if stuck is not None:
            # in some environment, the design gets stuck: it does not work in every one
            return DesignResult(None, stuck)
        specification = self.task.specification
        if constraint_indices is None:
            constraint_indices = specification.all_constraint_indices()
        self.stat = stat
        if self.local:
            return self._check_worst_case(design, constraint_indices, short_evaluation)
        return self._check_members(design, constraint_indices, short_evaluation)

    def _check_worst_case(self, design: paynt.parameter_space.parameter_space.ParameterSpace, constraint_indices: Any, short_evaluation: bool) -> DesignResult:
        specification = self.task.specification
        mdp, _choices = self.colored_mdp.build(design)
        if self.stat is not None:
            self.stat.iteration(mdp)
        design_result = DesignResult(None)
        design_result.mdp = mdp

        def worst_case(index: int, prop: paynt.specification.property.Property) -> Any:
            result = check_by_policy_iteration_if_capped(mdp, prop, alt=True)
            design_result.worst[index] = (prop, result)
            reaching = reaching_property(prop)
            if reaching is not None and prop.maximizing and result.value != math.inf:
                # the least reward is finite even if some member misses the target, whose reward is infinite
                missing = check_by_policy_iteration_if_capped(mdp, reaching, alt=True)
                if missing.sat is False:
                    design_result.worst[index] = (reaching, missing)
                    return paynt.specification.property_result.PropertyResult(prop, missing.result, math.inf)
            return result

        results: list[Any] = [None for _ in specification.constraints]
        for index in constraint_indices:
            results[index] = worst_case(index, specification.constraints[index])
            if short_evaluation and results[index].sat is False:
                break
        spec_result = paynt.specification.property_result.SpecificationResult()
        spec_result.constraints_result = paynt.specification.property_result.ConstraintsResult(results)
        if specification.optimality is not None and not (short_evaluation and spec_result.constraints_result.sat is False):
            spec_result.optimality_result = worst_case(len(specification.constraints), specification.optimality)
        design_result.result = spec_result
        return design_result

    def _check_members(self, design: paynt.parameter_space.parameter_space.ParameterSpace, constraint_indices: Any, short_evaluation: bool) -> DesignResult:
        specification = self.task.specification
        design_result = DesignResult(None)

        def worst_case(index: int, prop: paynt.specification.property.Property) -> Any:
            # a member that misses the target has an infinite reward, which no search by the value of the reward finds (see Property.result_valid)
            reaching = reaching_property(prop)
            member = self._violating_member(design, reaching) if reaching is not None else None
            if member is None and isinstance(prop, paynt.specification.property.OptimalityProperty):
                member = self._worst_member(design, prop)
            elif member is None:
                member = self._violating_member(design, prop)
                if member is None:
                    # every member satisfies it, though its worst value is not known
                    return paynt.specification.property_result.PropertyResult(prop, None, None, sat=True)
            design_result.members[index] = member
            result = self.plain.build_assignment(member).model_check_property(prop)
            if index < len(specification.constraints) and reaching is None and result.sat is not False:
                # the search found it to violate the constraint, its own Markov chain does not (within the precision of each): the design is not shown to
                # satisfy it in every environment
                design_result.unsettled = True
                result.sat = False
            return result

        results: list[Any] = [None for _ in specification.constraints]
        for index in constraint_indices:
            results[index] = worst_case(index, specification.constraints[index])
            if short_evaluation and results[index].sat is False:
                break
        spec_result = paynt.specification.property_result.SpecificationResult()
        spec_result.constraints_result = paynt.specification.property_result.ConstraintsResult(results)
        if specification.optimality is not None and not (short_evaluation and spec_result.constraints_result.sat is False):
            spec_result.optimality_result = worst_case(len(specification.constraints), specification.optimality)
        design_result.result = spec_result
        return design_result

    def _violating_member(
        self, design: paynt.parameter_space.parameter_space.ParameterSpace, prop: paynt.specification.property.Property
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """A member of the design that violates prop, by AR on its negation; None if there is none."""
        specification = paynt.specification.property.Specification([prop.negate()])
        return self._search(design, paynt.task.SynthesisTask.from_specification(specification, use_exact=self.task.use_exact))

    def _worst_member(
        self, design: paynt.parameter_space.parameter_space.ParameterSpace, optimality: paynt.specification.property.OptimalityProperty
    ) -> paynt.parameter_space.parameter_space.ParameterSpace:
        """A member of the design with the worst value of the objective, by AR on the opposite objective; with relative error 0, as stopping early could
        overestimate the worst case."""
        opposite = optimality.negate()
        exact_opposite = paynt.specification.property.OptimalityProperty(opposite.property, 0, optimality.use_exact)
        exact_opposite.discount_factor_correction = opposite.discount_factor_correction
        specification = paynt.specification.property.Specification([exact_opposite])
        member = self._search(design, paynt.task.SynthesisTask.from_specification(specification, use_exact=optimality.use_exact))
        # every member has a value, the worst one included
        assert member is not None, f"no member of {design} has a value of {optimality}"
        return member

    def _search(
        self, design: paynt.parameter_space.parameter_space.ParameterSpace, task: paynt.task.SynthesisTask
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """The member of the design that AR finds for the task.

        A check that value iteration stopped at the iteration cap can be far off and send the search the wrong way, either way: then the search is repeated by
        policy iteration.
        """
        capped = paynt.synthesizer.statistic.Statistic.mdp_checks_stopped_by_cap
        member = self._run_ar(design, task)
        if paynt.synthesizer.statistic.Statistic.mdp_checks_stopped_by_cap > capped:
            with policy_iteration():
                member = self._run_ar(design, task)
        return member

    def _run_ar(
        self, design: paynt.parameter_space.parameter_space.ParameterSpace, task: paynt.task.SynthesisTask
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        import paynt.synthesizer.synthesizer_ar

        synthesizer = paynt.synthesizer.synthesizer_ar.SynthesizerAR(self.plain, task)
        with _quiet():
            member = synthesizer.synthesize(design, print_stats=False)
        self._count(synthesizer)
        if synthesizer.stopped_by is not None:
            raise Stopped(synthesizer.stopped_by)
        return member

    def _count(self, synthesizer: Any) -> None:
        """Count the models that a search for a member checked."""
        if self.stat is None or synthesizer.stat is None:
            return
        self.stat.iterations_mdp = (self.stat.iterations_mdp or 0) + (synthesizer.stat.iterations_mdp or 0)
        self.stat.acc_size_mdp += synthesizer.stat.acc_size_mdp
        self.stat.iterations_dtmc = (self.stat.iterations_dtmc or 0) + (synthesizer.stat.iterations_dtmc or 0)
        self.stat.acc_size_dtmc += synthesizer.stat.acc_size_dtmc

    def member(self, design: paynt.parameter_space.parameter_space.ParameterSpace, design_result: DesignResult, index: int) -> Any:
        """The member (a full assignment) of the design that attains the worst case of property index (the objective's is the number of constraints).

        None if every member satisfies the constraint, which no member then attains.
        """
        if design_result.stuck is not None:
            return design_result.stuck
        if not self.local:
            return design_result.members.get(index)
        prop, result = design_result.worst[index]
        selection = self.colored_mdp.scheduler_selection(design_result.mdp, result.result.get_scheduler(), prop)
        member = design.copy()
        for parameter in self.colored_mdp.forall_parameters:
            options = selection[parameter] or design.parameter_options(parameter)
            member.parameter_set_options(parameter, [options[0]])
        return member
