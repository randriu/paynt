from __future__ import annotations

from typing import Any

import paynt.colored_mdp
import paynt.task
import paynt.synthesizer.search_node
import paynt.synthesizer.synthesizer
import paynt.synthesizer.conflict_generator.auto
import paynt.synthesizer.forall
import paynt.parameter_space.parameter_space
import paynt.parameter_space.smt
import paynt.parameter_space.constraints
import paynt.utils.error_handling

import logging

logger = logging.getLogger(__name__)


class SynthesizerCEGIS(paynt.synthesizer.synthesizer.Synthesizer):
    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        super().__init__(colored_mdp, task)
        paynt.utils.error_handling.require_floating_point(task.use_exact, "CEGIS (also inside hybrid)", "use --engine ar, onebyone or smpmc")
        paynt.utils.error_handling.require_no_step_bounds(
            task.specification,
            "CEGIS (also inside hybrid)",
            "its counterexamples need an until or reachability formula without a step bound",
            "use --engine onebyone or smpmc",
        )
        paynt.utils.error_handling.require_no_conditional(
            task.specification, "CEGIS (also inside hybrid)", "it has no counterexamples for them; use --engine ar, onebyone or smpmc"
        )

        # the DTMC conflict generator, or the MDP one for an assignment whose model still has nondeterminism
        self.conflict_generator = paynt.synthesizer.conflict_generator.auto.ConflictGeneratorAuto(colored_mdp, task)

        paynt.utils.error_handling.require_no_maximizing_reward(self.task.specification)
        paynt.utils.error_handling.require_no_negative_rewards(paynt.specification.property.Property.negative_rewards)

        # no constraint unless one is requested via --constraint
        self.constraint = paynt.parameter_space.constraints.build_constraint(task.constraint_name) if task.constraint_name else None

    @property
    def method_name(self) -> str:
        return "CEGIS " + self.conflict_generator.name

    def collect_conflict_requests(self, node: paynt.synthesizer.search_node.SearchNode, mc_result: Any) -> list[tuple[int, Any, Any]]:
        """Construct conflict request wrt each unsatisfiable property, pack such properties as well as their MDP results (if available)"""
        conflict_requests: list[tuple[int, Any, Any]] = []
        assert node.constraint_indices is not None
        for index in node.constraint_indices:
            member_result = mc_result.constraints_result.results[index]
            # short_evaluation=True (see analyze_parameter_space_assignment_cegis) stops checking constraints
            # as soon as one is UNSAT, leaving later indices None -- a spec with 2+ constraints reaches this
            # routinely, not just as an edge case; in sound mode only a violation the bounds show counts
            if member_result is None or member_result.sat is not False:
                continue
            prop: Any = self.task.specification.constraints[index]
            parameter_space_result = None
            if node.analysis_result is not None:
                assert node.analysis_result.constraints_result is not None
                parameter_space_result = node.analysis_result.constraints_result.results[index]
            conflict_requests.append((index, prop, parameter_space_result))
        if self.task.specification.optimality is not None:
            member_result = mc_result.optimality_result
            index = len(self.task.specification.constraints)
            prop = self.task.specification.optimality
            parameter_space_result = node.analysis_result.optimality_result if node.analysis_result is not None else None
            conflict_requests.append((index, prop, parameter_space_result))

        return conflict_requests

    def analyze_parameter_space_assignment_cegis(
        self, node: paynt.synthesizer.search_node.SearchNode, assignment: paynt.parameter_space.parameter_space.ParameterSpace
    ) -> tuple[list[Any], paynt.parameter_space.parameter_space.ParameterSpace | None]:
        """Analyze a single fixed assignment via CEGIS conflict analysis.

        :return: (1) list of conflicts to exclude from design space (might be empty)
        :return: (2) accepting assignment (or None)
        """
        assert node.mdp is not None, "analyzed parameter space does not have an associated underlying MDP"
        assert self.stat is not None
        if self.forall is not None:
            return self.analyze_design_cegis(node, assignment)

        try:
            dtmc = self.colored_mdp.build_assignment(assignment)
        except paynt.utils.error_handling.DeadlockedDesigns as error:
            return [self.deadlock_conflict(error)], None
        self.stat.iteration(dtmc)
        result = dtmc.check_specification(self.task.specification, node.constraint_indices, short_evaluation=True)
        # analyze model checking results
        accepting_assignment = None
        accepting, improving_value = result.accepting_dtmc(self.task.specification)
        if accepting:
            accepting_assignment = assignment
        if improving_value is not None:
            assert self.task.specification.optimality is not None
            self.task.specification.optimality.update_optimum(improving_value)
            self.best_assignment_value = improving_value
        if accepting and not self.task.specification.can_be_improved():
            return [], accepting_assignment
        if accepting is None:
            # sound mode: the bounds leave it open
            return [self.undecided_conflict(node, assignment, dtmc)], None

        conflict_requests = self.collect_conflict_requests(node, result)
        conflicts = self.conflict_generator.construct_conflicts(node, assignment, dtmc, conflict_requests)

        return conflicts, accepting_assignment

    def analyze_design_cegis(
        self, node: paynt.synthesizer.search_node.SearchNode, assignment: paynt.parameter_space.parameter_space.ParameterSpace
    ) -> tuple[list[Any], paynt.parameter_space.parameter_space.ParameterSpace | None]:
        """analyze_parameter_space_assignment_cegis for universally quantified parameters: the design of the assignment is checked in its worst case, and the
        conflict of a property comes from the member that attains it -- any design that agrees with it on the existential parameters of the conflict does as
        badly with the same values of the universally quantified ones."""
        assert self.forall is not None
        specification = self.task.specification
        design = paynt.synthesizer.forall.design_of(self.colored_mdp, assignment, node.parameter_space)
        design_result = self.forall.check(design, node.constraint_indices, short_evaluation=True, stat=self.stat)
        accepting, improving_value = design_result.accepting(specification)
        accepting_assignment = design if accepting else None
        if improving_value is not None:
            assert specification.optimality is not None
            specification.optimality.update_optimum(improving_value)
            self.best_assignment_value = improving_value
        if accepting and not specification.can_be_improved():
            return [], accepting_assignment

        existential = paynt.synthesizer.forall.existential_parameters(self.colored_mdp)
        if design_result.result is None or design_result.unsettled:
            # it gets stuck in some environment, or the member it fails for is no counterexample: rule out this design alone
            return [existential], None
        conflicts = []
        for request in self.collect_conflict_requests(node, design_result.result):
            index = request[0]
            if index == len(specification.constraints) and design_result.result.optimality_result is None:
                # the objective was not checked, as a constraint is violated
                continue
            member = self.forall.member(design, design_result, index)
            if member is None:
                continue
            if self.colored_mdp.feature_kind == "posmg":
                # Hybrid's bounds of a game hold against the opponent's best answer, so they do not bound the value of a member
                request = (index, request[1], None)
            dtmc = self.colored_mdp.build_assignment(member)
            [conflict] = self.conflict_generator.construct_conflicts(node, member, dtmc, [request])
            conflicts.append([parameter for parameter in conflict if parameter in existential])
        return conflicts, accepting_assignment

    def undecided_conflict(
        self, node: paynt.synthesizer.search_node.SearchNode, assignment: paynt.parameter_space.parameter_space.ParameterSpace, model: Any
    ) -> list[int]:
        """The conflict of an undecided design: the parameters its model depends on.

        Every design of the node that agrees with it there has the same model, and all of them are recorded undecided.
        """
        conflict = sorted(self.colored_mdp.relevant_parameters(assignment, model.deciding_states))
        undecided = node.parameter_space.copy()
        for parameter in conflict:
            undecided.parameter_set_options(parameter, assignment.parameter_options(parameter))
        self.record_undecided(undecided)
        return conflict

    def deadlock_conflict(self, error: paynt.utils.error_handling.DeadlockedDesigns) -> list[int]:
        """The conflict of a design that is skipped: the parameters that decide the choices on its way to the state it leaves without a choice, on which every
        design that agrees with it is skipped too."""
        conflict = sorted(self.colored_mdp.relevant_parameters(error.parameter_space, error.states))
        if len(conflict) == error.parameter_space.num_parameters:
            logger.warning(error)
        else:
            names = ", ".join(self.colored_mdp.parameter_space.parameter_name(parameter) for parameter in conflict)
            logger.warning(f"{error}; so is every design that agrees with it on {names}" if conflict else f"{error}; so is every design")
        return conflict

    def synthesize_one(self, node: paynt.synthesizer.search_node.SearchNode) -> paynt.parameter_space.parameter_space.ParameterSpace | None:

        # build the induced sub-MDP, mapping mdp states to parameter indices
        parent_selected_choices = node.parent_info.selected_choices if node.parent_info is not None else None
        try:
            node.mdp, node.selected_choices = self.colored_mdp.build(node.parameter_space, parent_selected_choices)
        except paynt.utils.error_handling.DeadlockedDesigns as error:
            logger.warning(error)
            self.explore(node.parameter_space)
            return None
        self.conflict_generator.initialize()

        # use sketch design space as a SAT baseline (TODO why?)
        smt_solver = paynt.parameter_space.smt.SmtSolver(self.colored_mdp.parameter_space, self.constraint, self.colored_mdp, self.task)

        # CEGIS loop
        assignment = smt_solver.pick_assignment(node)
        while assignment is not None:
            if self.resource_limit_reached():
                break

            conflicts, accepting_assignment = self.analyze_parameter_space_assignment_cegis(node, assignment)
            if accepting_assignment is not None:
                self.best_assignment = accepting_assignment
                if not self.task.specification.can_be_improved():
                    return self.best_assignment

            pruned = smt_solver.exclude_conflicts(node, assignment, conflicts)
            assert self.explored is not None
            self.explored += pruned

            # construct next assignment
            assignment = smt_solver.pick_assignment(node)
        return self.best_assignment
