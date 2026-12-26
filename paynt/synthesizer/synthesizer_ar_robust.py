"""AR over the designs of a colored MDP with universally quantified parameters (robust synthesis, see paynt.synthesizer.forall), each node checked in the
environments found so far.

An environment is a value of the universally quantified parameters. With it fixed, the best case of a node bounds every design of the node in that environment,
so it bounds their worst cases too: a node whose best case in one environment violates the specification holds no admissible design. Where the best cases in
every environment come from one design, that design is checked in all of them (ForallChecker), and if one makes it fail, that environment is added and the node
checked again.
"""

from __future__ import annotations

from typing import Any

import paynt.colored_mdp
import paynt.parameter_space.parameter_space
import paynt.specification.property_result
import paynt.synthesizer.forall
import paynt.synthesizer.search_node
import paynt.synthesizer.synthesizer_ar
import paynt.task
import paynt.utils.error_handling
import paynt.utils.scoring

import logging

logger = logging.getLogger(__name__)


class RobustSearchNode(paynt.synthesizer.search_node.SearchNode):
    def __init__(
        self,
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace,
        parent_info: paynt.synthesizer.search_node.ParentInfo | None = None,
    ):
        super().__init__(parameter_space, parent_info)
        # the parameter to split the node on, and the options the best cases took
        self.splitter: int | None = None
        self.used_options: list[int] = []


class SynthesizerARRobust(paynt.synthesizer.synthesizer_ar.SynthesizerAR):
    search_node_type = RobustSearchNode
    # it checks and splits the nodes its own way, only the order of the open nodes and lazy pruning are those of AR
    search_settings = ("search", "lazy_pruning")

    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        super().__init__(colored_mdp, task)
        assert self.forall is not None, "robust AR needs universally quantified parameters"
        self.existential = paynt.synthesizer.forall.existential_parameters(colored_mdp)
        # the environments found so far, each the option of every universally quantified parameter; kept for the whole run
        self.environments: list[dict[int, int]] = []

    @property
    def method_name(self) -> str:
        return "AR (robust)"

    def verify_parameter_space(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        assert isinstance(node, RobustSearchNode)
        if node.constraint_indices is None:
            node.constraint_indices = list(self.task.specification.all_constraint_indices())
        if self.num_designs(node.parameter_space) == 1:
            self.check_design_node(node)
            return
        if not self.environments:
            self.environments.append({parameter: node.parameter_space.parameter_options(parameter)[0] for parameter in self.colored_mdp.forall_parameters})
        while True:
            candidate = self.check_in_environments(node)
            if candidate is None:
                return
            environment = self.check_candidate(node, candidate)
            if environment is None:
                return
            if environment in self.environments:
                # it changes nothing (the bounds are only as precise as model checking): split the node instead
                self.split_somewhere(node)
                return
            self.environments.append(environment)

    def node_result(self, node: RobustSearchNode, can_improve: bool, bound: Any = None) -> None:
        """The analysis result of the node: every constraint stays undecided for its subnodes, and the best case of the objective bounds them."""
        specification = self.task.specification
        assert node.constraint_indices is not None
        results: list[Any] = [None for _ in specification.constraints]
        for index in node.constraint_indices:
            results[index] = paynt.specification.property_result.MdpPropertyResult(specification.constraints[index])
        spec_result = paynt.specification.property_result.MdpSpecificationResult()
        spec_result.constraints_result = paynt.specification.property_result.ConstraintsResult(results)
        if specification.optimality is not None:
            spec_result.optimality_result = paynt.specification.property_result.MdpOptimalityResult(specification.optimality)
            spec_result.optimality_result.primary = bound
        spec_result.can_improve = can_improve
        node.analysis_result = spec_result

    def check_in_environments(self, node: RobustSearchNode) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """Check the node in each environment found so far: rule it out, or set where to split it (returning None both times), or return the design that the
        best cases in all of them come from."""
        specification = self.task.specification
        assert node.constraint_indices is not None
        properties = [specification.constraints[index] for index in node.constraint_indices]
        if specification.optimality is not None:
            properties.append(specification.optimality)
        # the tightest best case of the objective
        bound = None
        # (MDP, property, result, the options the best case takes) of every environment and property
        best_cases = []
        for environment in self.environments:
            space = node.parameter_space.copy()
            for parameter, option in environment.items():
                space.parameter_set_options(parameter, [option])
            try:
                mdp, _choices = self.colored_mdp.build(space)
            except paynt.utils.error_handling.DeadlockedDesigns:
                # every design gets stuck in this environment
                self.node_result(node, False)
                return None
            assert self.stat is not None
            self.stat.iteration(mdp)
            for prop in properties:
                result = mdp.model_check_property(prop)
                if result.sat is False:
                    # it rules the node out: not by a value that value iteration left at the iteration cap
                    result = paynt.synthesizer.forall.check_by_policy_iteration_if_capped(mdp, prop)
                if prop.best_case_is_unknown(result.value):
                    # a maximized reward that some design misses the target for: no bound
                    continue
                if result.sat is False:
                    # no design does well enough in this environment
                    self.node_result(node, False)
                    return None
                if prop is specification.optimality and (bound is None or prop.op(bound.value, result.value)):
                    bound = result
                selection = self.colored_mdp.scheduler_selection(mdp, result.result.get_scheduler(), prop)
                selection = [options if parameter in self.existential else [] for parameter, options in enumerate(selection)]
                best_cases.append((mdp, prop, result, selection))
        self.node_result(node, True, bound)

        # a best case taken by several designs, then best cases of different designs
        for mdp, prop, result, selection in best_cases:
            if any(len(options) > 1 for options in selection):
                best_case = paynt.specification.property_result.MdpPropertyResult(prop, primary=result, primary_selection=selection)
                scores = paynt.synthesizer.synthesizer_ar.scheduler_scores(self.colored_mdp, self.task, mdp, best_case)
                assert scores is not None
                node.splitter = paynt.utils.scoring.parameters_with_max_score(scores)[0]
                node.used_options = selection[node.splitter]
                return None
        disagreements = paynt.utils.scoring.compute_incompatibility_levels([selection for _, _, _, selection in best_cases])
        if disagreements:
            node.splitter = paynt.utils.scoring.parameters_with_max_incompatibility(disagreements)[0]
            node.used_options = disagreements[node.splitter]
            return None
        candidate = node.parameter_space.copy()
        for parameter in self.existential:
            used = [options[0] for _, _, _, selection in best_cases for options in [selection[parameter]] if options]
            candidate.parameter_set_options(parameter, [used[0] if used else node.parameter_space.parameter_options(parameter)[0]])
        return candidate

    def check_candidate(self, node: RobustSearchNode, candidate: paynt.parameter_space.parameter_space.ParameterSpace) -> dict[int, int] | None:
        """Check the design in every environment: an environment that makes it fail, or where its worst value of the objective lies below the bound of the node;
        None if the node is decided."""
        assert self.forall is not None and node.analysis_result is not None
        specification = self.task.specification
        design_result = self.forall.check(candidate, node.constraint_indices, stat=self.stat)
        accepting, value = design_result.accepting(specification)
        optimality = specification.optimality
        if accepting:
            self.best_assignment = candidate
            if optimality is None:
                node.analysis_result.can_improve = False
                return None
            self.best_assignment_value = value
            optimality.update_optimum(value)
            bound = node.analysis_result.optimality_result.primary
            if bound is None:
                # no environment bounds the node (see Property.best_case_is_unknown): better designs may remain, which only a split finds
                self.split_somewhere(node)
                return None
            if not optimality.meets_op(bound.optimistic_value, value):
                # it attains the best case of the node
                node.analysis_result.can_improve = False
                return None
        # the environment of the member where it fails: a violated constraint, else the objective
        assert node.constraint_indices is not None
        constraints_result = design_result.result.constraints_result if design_result.result is not None else None
        indices = [index for index in node.constraint_indices if constraints_result is None or constraints_result.results[index].sat is False]
        if not indices:
            indices = [len(specification.constraints)]
        member = self.forall.member(candidate, design_result, indices[0])
        assert member is not None
        return {parameter: member.parameter_options(parameter)[0] for parameter in self.colored_mdp.forall_parameters}

    def split_somewhere(self, node: RobustSearchNode) -> None:
        """Split the node in halves, on its first existential parameter with several options."""
        node.splitter = next(parameter for parameter in self.existential if node.parameter_space.parameter_num_options(parameter) > 1)
        node.used_options = []
        assert node.analysis_result is not None
        node.analysis_result.can_improve = True

    def split_undecided_space(self, node: paynt.synthesizer.search_node.SearchNode) -> list[paynt.synthesizer.search_node.SearchNode]:
        assert isinstance(node, RobustSearchNode) and node.splitter is not None
        if len(node.used_options) > 1:
            core_suboptions, other_suboptions = node.parameter_space.suboptions_enumerate(node.splitter, node.used_options)
            # DFS solves core first
            suboptions = [other_suboptions] + core_suboptions if other_suboptions else core_suboptions
        else:
            suboptions = node.parameter_space.suboptions_half(node.splitter)
        return node.split(node.splitter, suboptions)
