from __future__ import annotations

from typing import Any

import paynt.colored_mdp
import paynt.parameter_space.constraints
import paynt.parameter_space.parameter_space
import paynt.parameter_space.smt
import paynt.synthesizer.forall
import paynt.synthesizer.search_node
import paynt.task
import paynt.synthesizer.synthesizer
import paynt.utils.error_handling

import logging

logger = logging.getLogger(__name__)


class SynthesizerOneByOne(paynt.synthesizer.synthesizer.Synthesizer):
    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        super().__init__(colored_mdp, task)
        # no constraint unless one is requested via --constraint
        self.constraint = paynt.parameter_space.constraints.build_constraint(task.constraint_name) if task.constraint_name else None

    @property
    def method_name(self) -> str:
        return "1-by-1"

    def synthesize_one(self, node: paynt.synthesizer.search_node.SearchNode) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        smt_solver = None
        if self.constraint is not None:
            smt_solver = paynt.parameter_space.smt.SmtSolver(self.colored_mdp.parameter_space, self.constraint, self.colored_mdp, self.task)

        if self.colored_mdp.forall_parameters:
            assignments = paynt.synthesizer.forall.designs(self.colored_mdp, node.parameter_space)
        else:
            assignments = (node.parameter_space.construct_assignment(combination) for combination in node.parameter_space.all_combinations())
        for assignment in assignments:
            if self.resource_limit_reached():
                break

            if smt_solver is not None and not smt_solver.admits(assignment):
                self.explore(assignment)
                continue
            assert self.stat is not None
            if self.forall is not None:
                design_result = self.forall.check(assignment, short_evaluation=True, stat=self.stat)
                accepting, improving_value = design_result.accepting(self.task.specification)
            else:
                try:
                    dtmc = self.colored_mdp.build_assignment(assignment)
                except paynt.utils.error_handling.DeadlockedDesigns as error:
                    logger.warning(error)
                    self.explore(assignment)
                    continue
                self.stat.iteration(dtmc)
                result = dtmc.check_specification(self.task.specification, short_evaluation=True)
                accepting, improving_value = result.accepting_dtmc(self.task.specification)
            self.explore(assignment)

            if accepting is None:
                # sound mode: the bounds leave its verdict open
                self.record_undecided(assignment)
            if accepting:
                self.best_assignment = assignment
            if improving_value is not None:
                assert self.task.specification.optimality is not None
                self.task.specification.optimality.update_optimum(improving_value)
                self.best_assignment_value = improving_value
            if accepting and not self.task.specification.can_be_improved():
                return self.best_assignment

        return self.best_assignment

    def evaluate_all(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, prop: Any, keep_value_only: bool = False) -> list[Any]:

        evaluations = []
        assert self.stat is not None
        for parameter_combination in parameter_space.all_combinations():
            if self.resource_limit_reached():
                break
            assignment = parameter_space.construct_assignment(parameter_combination)
            try:
                model = self.colored_mdp.build_assignment(assignment)
            except paynt.utils.error_handling.DeadlockedDesigns as error:
                # not a design: it has no evaluation
                logger.warning(error)
                self.explore(assignment)
                continue
            self.stat.iteration(model)
            result = model.model_check_property(prop)
            if result.sat is None:
                # sound mode: the bounds leave its verdict open
                self.record_undecided(assignment)
            if keep_value_only:
                evaluation: Any = result.value
            else:
                # a member of a family is an MDP, so it comes with the policy that attains its value; a DTMC needs none
                policy = None
                if result.sat and self.colored_mdp.feature_kind == "family":
                    from paynt.mdp_family import _utils as mdp_family_utils

                    actions = mdp_family_utils.scheduler_to_policy(self.colored_mdp, result.result.get_scheduler(), model)
                    policy = (actions, [state for state, action in enumerate(actions) if action is not None])
                evaluation = paynt.synthesizer.synthesizer.ParameterSpaceEvaluation(assignment, result.value, result.sat, policy)
            evaluations.append(evaluation)
            self.explore(assignment)
        return evaluations

    def export_evaluation_result(self, evaluations: list[Any], export_filename_base: str) -> None:
        import json

        parameter_space_to_evaluation_parsed = []
        for evaluation in evaluations:
            parameter_space = evaluation.parameter_space
            policy = evaluation.policy
            if evaluation.sat is None:
                policy = "UNDECIDED"
            elif not evaluation.sat:
                policy = "UNSAT"
            elif policy is None:
                policy = "SAT"
            else:
                from paynt.mdp_family import _utils as mdp_family_utils

                policy = mdp_family_utils.policy_to_state_valuation_actions(self.colored_mdp, policy)
            parameter_space_to_evaluation_parsed.append((str(parameter_space), policy))
        policies_string = json.dumps(parameter_space_to_evaluation_parsed, indent=2)
        policies_filename = export_filename_base + ".json"
        with open(policies_filename, "w") as file:
            file.write(policies_string)
        logger.info(f"exported satisfied members and correponding policies to {policies_filename}")
