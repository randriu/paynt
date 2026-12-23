from __future__ import annotations

import collections
from collections.abc import Callable
import math
import time
from typing import Any

import paynt.colored_mdp
import paynt.task
import paynt.parameter_space.parameter_space
import paynt.synthesizer.synthesizer
import paynt.synthesizer.search_node
import paynt.specification.property
import paynt.specification.property_result
import paynt.model.model
import paynt.utils.conditional
import paynt.utils.error_handling
import paynt.utils.scoring

import logging

logger = logging.getLogger(__name__)


def expected_visits(task: paynt.task.SynthesisTask, mdp: Any, result: paynt.specification.property_result.MdpPropertyResult) -> list[float]:
    """The expected visits of the states of mdp under the scheduler of the best case of result (cached on result)."""
    if result.expected_visits is None:
        choices = result.primary.result.get_scheduler().compute_action_support(mdp.model.nondeterministic_choice_indices)
        visits = paynt.model.model.ModelIndex.compute_expected_visits(mdp.model, result.prop, choices, disable_expected_visits=task.disable_expected_visits)
        # a heuristic, which needs no exact numbers
        result.expected_visits = [float(value) for value in visits] if result.prop.use_exact else visits
    return result.expected_visits


def option_weights(
    colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, result: paynt.specification.property_result.MdpPropertyResult
) -> dict[int, dict[int, tuple[float, int]]]:
    """For each parameter the scheduler of the best case of result uses with several options, the weight of each of them: the expected visits of the states
    where the scheduler's choice has the option, and the number of these states (cached on result)."""
    if result.option_weights is None:
        assert result.primary_selection is not None
        visits = expected_visits(task, mdp, result)
        scheduler = result.primary.result.get_scheduler()
        choices, weights = [], []
        for state, choice in enumerate(paynt.model.model.ModelIndex.scheduler_choices(scheduler, mdp.model, mdp.underlying_mdp_choice_map)):
            # a state the scheduler does not reach is never visited
            if choice is not None and visits[state] != 0:
                choices.append(choice)
                weights.append(visits[state])
        option_weights = colored_mdp.coloring.collectHoleOptionWeights(choices, weights)
        result.option_weights = {parameter: option_weights[parameter] for parameter, options in enumerate(result.primary_selection) if len(options) > 1}
    return result.option_weights


def round_scheduler(
    colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, result: paynt.specification.property_result.MdpPropertyResult
) -> list[list[int]]:
    """A design close to the inconsistent scheduler of the best case of result: each parameter it uses with several options takes the one with the most weight
    (see option_weights)."""
    assert result.primary_selection is not None
    selection = [list(options) for options in result.primary_selection]
    for parameter, weights in option_weights(colored_mdp, task, mdp, result).items():
        selection[parameter] = [max(selection[parameter], key=lambda option: weights.get(option, (0.0, 0)))]
    return selection


def scheduler_scores(
    colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, result: paynt.specification.property_result.MdpPropertyResult
) -> dict[int, float] | None:
    prop = result.prop
    assert result.primary_selection is not None
    inconsistent_assignments = {parameter: options for parameter, options in enumerate(result.primary_selection) if len(options) > 1}
    if prop.is_conditional:
        # Storm gives no state values for it
        return paynt.utils.conditional.backward_scores(colored_mdp, mdp, prop, result.primary.result.get_scheduler(), inconsistent_assignments)
    choice_values = paynt.model.model.ModelIndex.choice_values(mdp.model, prop, result.primary.result.get_value_vector())
    if prop.use_exact:
        # a heuristic, which needs no exact numbers
        choice_values = [float(value) for value in choice_values]
    visits = expected_visits(task, mdp, result)
    # POMDP has a specialized, hand-optimized scorer for the common posterior-unaware case; every other
    # colored-MDP variant (and posterior-aware POMDPs) uses the generic implementation. Dispatched by
    # feature_kind, not an isinstance check, so this module never needs to import paynt.pomdp.
    if colored_mdp.feature_kind == "pomdp" and not colored_mdp.feature_info.posterior_aware:
        scores = paynt.utils.scoring.estimate_scheduler_difference_pomdp(
            colored_mdp, mdp.model, mdp.underlying_mdp_choice_map, inconsistent_assignments, choice_values, visits
        )
    else:
        scores = paynt.utils.scoring.estimate_scheduler_difference(
            colored_mdp, mdp.model, mdp.underlying_mdp_choice_map, inconsistent_assignments, choice_values, visits
        )
    return scores


def scheduler_scores_combined(colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, results: list[Any]) -> dict[int, float]:
    """Aggregate v(h) across every still-relevant property (MdpSpecificationResult.undecided_results()), taking the max per parameter across properties that
    consider it inconsistent.

    A property whose own selection is already fully consistent contributes nothing here (it's an L(h) candidate instead, handled by the caller).
    """
    combined: dict[int, float] = {}
    for result in results:
        if all(len(options) <= 1 for options in result.primary_selection):
            continue
        scores = scheduler_scores(colored_mdp, task, mdp, result)
        assert scores is not None
        for parameter, score in scores.items():
            if parameter not in combined or score > combined[parameter]:
                combined[parameter] = score
    return combined


def set_design_apart(
    colored_mdp: paynt.colored_mdp.ColoredMdp, node: paynt.synthesizer.search_node.SearchNode, result: Any = None
) -> tuple[int, list[list[int]]]:
    """(the splitter, its suboptions) that separate the design of a consistent scheduler from the others on one parameter it uses.

    The designs that agree with it on every parameter it uses behave like it, so each such split brings it closer to a node of its own.

    :param result: the result whose scheduler it is; None if there is none (every design satisfies the constraints, but the one tried is skipped): then the node
        is halved
    """
    assert node.mdp is not None
    used = colored_mdp.scheduler_selection(node.mdp, result.primary.result.get_scheduler(), result.prop) if result is not None else []
    splitters = [parameter for parameter, options in enumerate(used) if options and node.parameter_space.parameter_num_options(parameter) > 1]
    if not splitters:
        # every design of the node agrees with it where it matters, though the model has not collapsed into one design yet
        splitter = next(parameter for parameter in range(node.parameter_space.num_parameters) if node.parameter_space.parameter_num_options(parameter) > 1)
        return splitter, node.parameter_space.suboptions_half(splitter)
    splitter = splitters[0]
    [option] = result.primary_selection[splitter]
    others = [other for other in node.parameter_space.parameter_options(splitter) if other != option]
    # DFS takes the last one first
    return splitter, [others, [option]]


def order_by_weight(
    colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, results: list[Any], splitter: int, options: list[int]
) -> list[int]:
    """The options, the one the schedulers of the results use with the most weight last (see option_weights), so that the depth-first search takes it first."""
    total = summed_option_weights(colored_mdp, task, mdp, results, splitter)
    # stable: options of equal weight keep their order
    return sorted(options, key=lambda option: total.get(option, (0.0, 0)))


def summed_option_weights(
    colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, mdp: Any, results: list[Any], splitter: int
) -> dict[int, tuple[float, int]]:
    """The weights of the options of splitter (see option_weights), summed over the results whose scheduler uses it with several options."""
    total: dict[int, tuple[float, int]] = {}
    for result in results:
        if len(result.primary_selection[splitter]) <= 1 or not can_round(colored_mdp, result.prop):
            continue
        for option, (weight, count) in option_weights(colored_mdp, task, mdp, result)[splitter].items():
            previous = total.get(option, (0.0, 0))
            total[option] = (previous[0] + weight, previous[1] + count)
    return total


def binary_suboptions(options: list[int], used: list[int], weights: dict[int, tuple[float, int]], mode: str) -> list[list[int]]:
    """Two suboptions of a parameter with these options, of which the schedulers use several (with these weights, see option_weights), the one with the
    heaviest used option last:

    - "one-vs-rest": the heaviest used option against all the others
    - "unused-with-heaviest": the heaviest used option and the unused ones against the other used options
    - "balanced": the used options in two groups of about equal weight, the unused ones with the lighter group
    """
    assert len(used) > 1
    ordered = sorted(used, key=lambda option: weights.get(option, (0.0, 0)))
    heaviest = ordered[-1]
    unused = [option for option in options if option not in used]
    if mode == "one-vs-rest":
        first, rest = [heaviest], [option for option in options if option != heaviest]
    elif mode == "unused-with-heaviest":
        first, rest = [heaviest] + unused, [option for option in used if option != heaviest]
    elif mode == "balanced":
        groups: tuple[list[int], list[int]] = ([], [])
        loads = [0.0, 0.0]
        for option in reversed(ordered):
            # the lighter group, the smaller among equals
            index = min((0, 1), key=lambda i: (loads[i], len(groups[i])))
            groups[index].append(option)
            loads[index] += weights.get(option, (0.0, 0))[0]
        groups[min((0, 1), key=lambda i: (loads[i], len(groups[i])))].extend(unused)
        first, rest = groups
    else:
        raise AssertionError(mode)
    return [sorted(rest), sorted(first)]


def can_round(colored_mdp: paynt.colored_mdp.ColoredMdp, prop: Any) -> bool:
    """Whether option_weights can read the scheduler of prop: not the scheduler with memory of a conditional property, nor a game's."""
    return not prop.is_conditional and colored_mdp.feature_kind not in ("posmg", "dt")


def split_parameter_space(
    colored_mdp: paynt.colored_mdp.ColoredMdp,
    task: paynt.task.SynthesisTask,
    node: paynt.synthesizer.search_node.SearchNode,
    order_children: bool = False,
    binary: str | None = None,
    score_factor: Callable[[int], float] | None = None,
) -> list[paynt.synthesizer.search_node.SearchNode]:
    """AR splitting step: pick a parameter to split node's parameter_space on and split its options into subspaces, wrapped as child search nodes.

    :param colored_mdp: anything exposing .parameter_space/.coloring -- any ColoredMdp qualifies
    :param task: the SynthesisTask currently being solved (not read from colored_mdp -- it doesn't carry one)
    :param node: the SearchNode currently being split
    :param order_children: whether the child with the option the schedulers use most (see option_weights) comes last, to be explored first
    :param binary: None to split the options the schedulers use one per child (and the others into one more), else always into two children, how is in
        binary_suboptions
    :param score_factor: what the score of each parameter is multiplied by when the parameter to split on is chosen by the scores
    """
    mdp = node.mdp
    assert mdp is not None
    # a deterministic node is split only when the design tried is skipped: the designs of the node that are not skipped all behave like that model
    assert node.analysis_result is not None
    results = node.analysis_result.undecided_results()

    # (i) L(h): disagreement among the undecided properties (the objective included) whose OWN scheduler is already fully consistent (a genuine candidate
    # delta_i) -- paper's stated priority
    candidates = [result for result in results if all(len(options) <= 1 for options in result.primary_selection)]
    disagreements = paynt.utils.scoring.compute_incompatibility_levels([result.primary_selection for result in candidates])

    used_options: list[int]
    # the parameter split on and its score, if chosen by the scores
    prediction: tuple[int, float] | None = None
    if disagreements:
        splitter = paynt.utils.scoring.parameters_with_max_incompatibility(disagreements)[0]
        used_options = disagreements[splitter]
    elif scores := scheduler_scores_combined(colored_mdp, task, mdp, results):
        # (ii) v(h) aggregated across every still-relevant property
        adjusted = {parameter: score * score_factor(parameter) for parameter, score in scores.items()} if score_factor is not None else scores
        splitter = paynt.utils.scoring.parameters_with_max_score(adjusted)[0]
        prediction = (splitter, scores[splitter])
        # order-preserving union across contributing properties -- NOT sorted(set(...)): suboptions_enumerate
        # builds one singleton bucket per entry in the given order, so reordering would silently change DFS
        # exploration order for multi-constraint specs and, more importantly, must reproduce
        # result.primary_selection[splitter] verbatim when there's exactly one contributing property (N=1)
        used_options = []
        for result in results:
            if len(result.primary_selection[splitter]) > 1:
                for option in result.primary_selection[splitter]:
                    if option not in used_options:
                        used_options.append(option)
        if order_children:
            used_options = order_by_weight(colored_mdp, task, mdp, results, splitter, used_options)
    else:
        # (iii) every scheduler left is one design, which does not settle the node (it violates a constraint, its value is not valid, or it is skipped): set
        # it apart
        return node.split(*set_design_apart(colored_mdp, node, candidates[0] if candidates else None))

    if len(used_options) > 1 and binary is not None:
        weights = summed_option_weights(colored_mdp, task, mdp, results, splitter)
        suboptions = binary_suboptions(node.parameter_space.parameter_options(splitter), used_options, weights, binary)
    else:
        if len(used_options) > 1:
            core_suboptions, other_suboptions = node.parameter_space.suboptions_enumerate(splitter, used_options)
        else:
            assert node.parameter_space.parameter_num_options(splitter) > 1
            core_suboptions = node.parameter_space.suboptions_half(splitter)
            other_suboptions = []
        if len(other_suboptions) == 0:
            suboptions = core_suboptions
        else:
            suboptions = [other_suboptions] + core_suboptions  # DFS solves core first

    # construct corresponding child search nodes (SearchNode.split snapshots node's ParentInfo-relevant
    # state and hands it to each freshly-split child, same as add_parent_info used to do manually here)
    children = node.split(splitter, suboptions)
    for child in children:
        child.split_prediction = prediction
    return children


class SynthesizerAR(paynt.synthesizer.synthesizer.Synthesizer):
    # search heuristics
    # round the inconsistent scheduler of an undecided node into a design and check it (see round_scheduler)
    harmonization = True
    # if positive, a rounded design that is not accepted doubles the number of nodes until the next is tried, up to this many; one that is accepted resets it
    harmonization_backoff = 64
    # without an objective, explore first the child with the option the scheduler uses most (see order_by_weight); with one it misleads the search
    order_children = True
    # skip a node whose parent's best case no longer beats the optimum, without checking it
    lazy_pruning = True
    # with an objective, the order of the open nodes: "dfs" or "best-first" (see BestFirst), by the best case of the parent; without one, always depth first
    search = "best-first"
    # best-first: explore a child of the node split last before the best open node if it is within this fraction of the gap between the best open node and
    # the optimum; a search without an optimum yet plunges
    plunge = 1.0
    # best-first: the key of an open node, "bound" (its best case, see objective_promise) or "estimate" (the value of its best design expected from that best
    # case and the inconsistency of its scheduler, see estimate_children)
    best_first_key = "bound"
    # best-first: check the children of a node as soon as it is explored, so that each one waits ordered by its own best case rather than its parent's
    eager_evaluation = True
    # with an objective, split a node into two children rather than one per option the scheduler uses: None, "one-vs-rest", "unused-with-heaviest" or
    # "balanced" (see binary_suboptions); without one, always one per option
    binary_split: str | None = "unused-with-heaviest"
    # with an objective, scale the score of each parameter by how much its splits lowered the best case so far, per unit of their score, against all splits
    # (see split_score_factor)
    learned_splitter = True

    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        super().__init__(colored_mdp, task)
        # what the heuristics did, for experiments
        self.search_counters: collections.Counter[str] = collections.Counter()
        # best_first_key "estimate": per parameter (None: all of them), the sum and the number of the drops of the best case observed per share of its weight
        # lost (see learn_pseudocost)
        self.pseudocosts: dict[int | None, tuple[float, int]] = {}
        self.estimate_time = 0.0
        # learned_splitter: per parameter (None: all of them), the sums of the drops of the best case its splits caused and of the scores they were chosen by,
        # and how many
        self.split_drops: dict[int | None, tuple[float, float, int]] = {}
        # harmonization_backoff: the nodes between two rounded designs, and those left until the next one
        self.harmonization_interval = 1
        self.harmonization_countdown = 0
        paynt.utils.error_handling.require_no_step_bounds(
            task.specification,
            "AR (also inside hybrid)",
            "it splits the family by the choices of Storm's best scheduler of the family's MDP, and " + paynt.utils.error_handling.NO_SCHEDULER_FOR_STEP_BOUNDS,
            "use --method onebyone or smpmc",
        )

    @property
    def method_name(self) -> str:
        return "AR"

    def check_specification(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        """Check specification for mdp or smg based on self.colored_mdp."""
        mdp = node.mdp
        assert mdp is not None

        model: paynt.model.model.Mdp
        if self.colored_mdp.feature_kind == "posmg":
            # local, not `import paynt.pomdp.posmg._utils`: that form binds the name `paynt` itself in this
            # function's local scope (Python's static scoping applies to the whole function body regardless
            # of control flow), which would break every other bare `paynt.x` reference below whenever this
            # branch isn't taken
            from paynt.pomdp.posmg import _utils as posmg_utils

            model = posmg_utils.create_smg_from_mdp(self.colored_mdp.feature_info, mdp)
        else:
            model = mdp

        spec = self.task.specification
        if node.constraint_indices is None:
            node.constraint_indices = list(spec.all_constraint_indices())
        # the best and the worst case over several designs bound each of them; a single design is checked like its own model, by the best case alone (see
        # Mdp.check_specification)
        several_designs = node.parameter_space.size > 1
        sound = paynt.specification.property.Property.sound
        if sound and not several_designs:
            # its own model is a Markov chain, which Storm solves exactly
            model = self.colored_mdp.build_assignment(node.parameter_space)
        # a design of the node that satisfies the whole specification, found among the designs the best cases come from, and its value of the objective
        admissible_assignment: paynt.parameter_space.parameter_space.ParameterSpace | None = None
        admissible_value: Any = None

        results: list[paynt.specification.property_result.MdpPropertyResult | None] = [None for _ in spec.constraints]
        for index in node.constraint_indices:
            constraint = spec.constraints[index]
            result = paynt.specification.property_result.MdpPropertyResult(constraint)
            results[index] = result

            # the best case: if it violates the constraint, every design does (undecided in sound mode if the bounds leave it open, see Property.sound)
            result.primary = model.model_check_property(constraint)
            if result.primary.sat is False and not (several_designs and constraint.best_case_is_unknown(result.primary.value)):
                result.sat = False
                break
            if not several_designs:
                result.sat = result.primary.sat
                continue

            # a design the best case comes from may satisfy the whole specification, which says nothing about the other designs
            result.primary_selection, consistent = self.colored_mdp.scheduler_is_consistent(mdp, node, result.primary.result, spec, constraint)
            assignment = node.parameter_space.assume_options_copy(result.primary_selection) if consistent else None
            design = self.build_design(assignment, node) if assignment is not None else None
            if design is not None:
                accepting, value = design.check_specification(spec).accepting_dtmc(spec)
                better = admissible_assignment is None or (spec.optimality is not None and value is not None and spec.optimality.op(value, admissible_value))
                if accepting and better:
                    admissible_assignment, admissible_value = assignment, value

            if spec.optimality is None and len(node.constraint_indices) == 1 and not constraint.best_case_is_unknown(result.primary.value):
                # the only constraint left, without an objective: the worst case could only show that every design satisfies it, while one design is all the
                # search needs; it nearly never does, and a split finds such a design as soon (measured)
                continue
            # the worst case: if it satisfies the constraint, every design does
            result.secondary = model.model_check_property(constraint, alt=True)
            if mdp.is_deterministic and result.primary.value != result.secondary.value:
                logger.warning("WARNING: model is deterministic but min<max")
            if not constraint.best_case_is_unknown(result.primary.value):
                if result.secondary.sat is True:
                    result.sat = True
            elif result.secondary.value == math.inf:
                # the least reward is infinite too: no design surely reaches the target
                result.sat = False
                break
            # else some design may not surely reach the target, which no least reward satisfying the constraint rules out

        spec_result = paynt.specification.property_result.MdpSpecificationResult()
        spec_result.constraints_result = paynt.specification.property_result.ConstraintsResult(results)
        if self.harmonization and spec.optimality is None and admissible_assignment is None and spec_result.constraints_result.sat is None:
            admissible_assignment = self.harmonize_constraints(node, results)

        if spec.optimality is not None and spec_result.constraints_result.sat is not False:
            spec_result.optimality_result = self.check_objective(node, model, several_designs)
        elif spec_result.constraints_result.sat is True and admissible_assignment is None:
            # every design satisfies every constraint: any one that is not skipped will do
            assignment = node.parameter_space.pick_any()
            if not several_designs or self.build_design(assignment, node) is not None:
                admissible_assignment = assignment

        spec_result.evaluate(admissible_assignment, admissible_value)
        if sound and spec_result.can_improve and spec_result.constraints_result.sat is None and (not several_designs or mdp.is_deterministic):
            # undecided, and every design of the node behaves like the one checked, so no split decides it
            self.record_undecided(node.parameter_space)
            spec_result.can_improve = False
        node.analysis_result = spec_result

    def build_design(
        self, assignment: paynt.parameter_space.parameter_space.ParameterSpace, node: paynt.synthesizer.search_node.SearchNode | None = None
    ) -> paynt.model.model.SubMdp | None:
        """The model of a design of a node with several designs, or None if the design is skipped, which the other designs of the node need not be.

        :param node: the node, whose selected choices hold those of the design
        """
        try:
            return self.colored_mdp.build_assignment(assignment, node.selected_choices if node is not None else None)
        except paynt.utils.error_handling.DeadlockedDesigns:
            return None

    def check_objective(
        self, node: paynt.synthesizer.search_node.SearchNode, model: paynt.model.model.Mdp, several_designs: bool
    ) -> paynt.specification.property_result.MdpOptimalityResult:
        mdp = node.mdp
        assert mdp is not None
        spec = self.task.specification
        opt = spec.optimality
        assert opt is not None
        if several_designs and opt.is_conditional and opt.optimum is not None and not mdp.is_deterministic:
            return self.check_conditional_objective(node, model)
        result = paynt.specification.property_result.MdpOptimalityResult(opt)

        # the best case: no design does better; with a relative error, a node whose best case does not beat the threshold is not worth exploring
        result.primary = model.model_check_property(opt)
        if several_designs and opt.best_case_is_unknown(result.primary.value):
            # some design may improve the optimum, unless the least reward is infinite too: then no design surely reaches the target
            improves = model.model_check_property(opt, alt=True).value != math.inf
        else:
            improves = result.primary.sat
        if improves is False:
            result.can_improve = False
            return result

        result.can_improve = True
        if several_designs:
            result.primary_selection, consistent = self.colored_mdp.scheduler_is_consistent(mdp, node, result.primary.result, spec, opt)
            if not consistent:
                found = self.harmonize(node, result) if self.harmonization else None
                if found is not None:
                    result.improving_assignment, result.improving_value = found
                    # no design of the node does better than its best case
                    result.can_improve = opt.meets_op(result.primary.optimistic_value, result.improving_value)
                return result
            assignment = node.parameter_space.assume_options_copy(result.primary_selection)
        else:
            assignment = node.parameter_space
        # the design the best case comes from, the best design of the node
        design = self.build_design(assignment, node)
        if design is None:
            # it is skipped, the other designs may not be (the node of a single design that is skipped is never checked)
            return result
        res = design.check_specification(spec)
        assert res.constraints_result is not None
        value = res.optimality_result.value
        # in sound mode, each verdict is None if the bounds leave it open (see Property.sound)
        accepting, improving_value = res.accepting_dtmc(spec)
        if accepting:
            result.improving_assignment = assignment
            result.improving_value = improving_value
            # the best design of the node if it attains the best case; Storm's scheduler for a minimized reward may not (with an end component of zero
            # reward), and then another design may do better
            result.can_improve = several_designs and opt.meets_op(result.primary.optimistic_value, improving_value)
        elif several_designs and not opt.result_valid(value):
            # it never surely reaches the target, the other designs may: the best case is infinite, or Storm's scheduler for a finite one is not the best (for
            # a minimized reward it can pick a choice that leaves the target unreachable)
            pass
        elif res.optimality_result.sat is False:
            # it does not beat the threshold, so no design does
            result.can_improve = False
        elif not several_designs or mdp.is_deterministic:
            # the designs all behave like it: it violates a constraint, or it is undecided
            if res.constraints_result.sat is not False:
                self.record_undecided(node.parameter_space)
            result.can_improve = False
        # else it improves the optimum (or may) but violates a constraint (or may), which other designs may satisfy
        return result

    def harmonize(
        self, node: paynt.synthesizer.search_node.SearchNode, result: paynt.specification.property_result.MdpPropertyResult
    ) -> tuple[paynt.parameter_space.parameter_space.ParameterSpace, Any] | None:
        """Round the inconsistent scheduler of the best case of result into a design of the node (see round_scheduler) and check it.

        :return: the design and its value of the objective if it satisfies the specification (with an objective, improves the optimum), else None
        """
        if not can_round(self.colored_mdp, result.prop):
            return None
        if self.harmonization_backoff > 0 and self.harmonization_countdown > 0:
            self.harmonization_countdown -= 1
            return None
        assert node.mdp is not None
        start = time.perf_counter()
        selection = round_scheduler(self.colored_mdp, self.task, node.mdp, result)
        assignment = node.parameter_space.assume_options_copy(selection)
        self.search_counters["rounded designs"] += 1
        design = self.build_design(assignment, node)
        spec = self.task.specification
        accepting, value = design.check_specification(spec).accepting_dtmc(spec) if design is not None else (False, None)
        self.search_counters["harmonization ms"] += round(1000 * (time.perf_counter() - start))
        if self.harmonization_backoff > 0:
            self.harmonization_interval = 1 if accepting else min(2 * self.harmonization_interval, self.harmonization_backoff)
            self.harmonization_countdown = self.harmonization_interval - 1
        if not accepting:
            return None
        self.search_counters["rounded designs accepted"] += 1
        return assignment, value

    def harmonize_constraints(
        self, node: paynt.synthesizer.search_node.SearchNode, results: list[paynt.specification.property_result.MdpPropertyResult | None]
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """A design of the node that satisfies the constraints, found by rounding the inconsistent scheduler of an undecided one (see harmonize), else None."""
        for result in results:
            if result is None or result.sat is not None or result.primary_selection is None:
                continue
            if all(len(options) <= 1 for options in result.primary_selection):
                # consistent: its design was checked already
                continue
            found = self.harmonize(node, result)
            if found is not None:
                return found[0]
        return None

    def check_conditional_objective(
        self, node: paynt.synthesizer.search_node.SearchNode, model: paynt.model.model.Mdp
    ) -> paynt.specification.property_result.MdpOptimalityResult:
        """check_objective for a conditional objective of a node with several designs, once there is an optimum: Storm decides whether some design improves on
        it, which is much faster than computing the best case (see paynt.utils.conditional.decide_improvement).

        The design of a consistent scheduler that does is then the one to improve on, until none does.
        """
        mdp = node.mdp
        assert mdp is not None
        spec = self.task.specification
        opt = spec.optimality
        assert opt is not None
        result = paynt.specification.property_result.MdpOptimalityResult(opt)
        bound = opt.threshold
        while True:
            result.primary = paynt.utils.conditional.decide_improvement(model, opt, bound)
            # if no design improves on the bound, the design found last, if any, is the best of the node
            result.can_improve = result.primary.sat
            if not result.primary.sat:
                return result
            result.primary_selection, consistent = self.colored_mdp.scheduler_is_consistent(mdp, node, result.primary.result, spec, opt)
            if not consistent:
                return result
            assignment = node.parameter_space.assume_options_copy(result.primary_selection)
            design = self.build_design(assignment, node)
            if design is None:
                # it is skipped, the other designs may not be
                return result
            res = design.check_specification(spec)
            assert res.constraints_result is not None
            value = res.optimality_result.guaranteed_value
            if not (res.constraints_result.sat is True and opt.result_valid(value) and opt.meets_op(value, bound)):
                # it violates a constraint, which other designs may satisfy; or it does not beat the bound after all, within the model checking precision
                return result
            result.improving_assignment, result.improving_value = assignment, value
            bound = value

    def verify_parameter_space(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        parent_selected_choices = node.parent_info.selected_choices if node.parent_info is not None else None
        try:
            node.mdp, node.selected_choices = self.colored_mdp.build(node.parameter_space, parent_selected_choices)
        except paynt.utils.error_handling.DeadlockedDesigns as error:
            # every design of the node is skipped: nothing in it to find
            logger.warning(error)
            node.analysis_result = paynt.specification.property_result.MdpSpecificationResult()
            node.analysis_result.can_improve = False
            return
        assert self.stat is not None

        # TODO include iteration_game in iteration? is it necessary?
        if self.colored_mdp.feature_kind == "posmg":
            self.stat.iteration_game(node.mdp.states)
        else:
            self.stat.iteration(node.mdp)

        self.check_specification(node)

    def update_optimum(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        assert node.analysis_result is not None
        ia = node.analysis_result.improving_assignment
        if ia is None:
            return
        optimality = self.task.specification.optimality
        if optimality is None:
            self.best_assignment = ia
            return
        iv = node.analysis_result.improving_value
        if not optimality.improves_optimum(iv):
            return
        optimality.update_optimum(iv)
        self.best_assignment = ia
        self.best_assignment_value = iv
        # logger.info(f"value {round(iv,4)} achieved after {round(paynt.utils.timer.GlobalTimer.read(),2)} seconds")
        if self.colored_mdp.feature_kind == "pomdp":
            from paynt.pomdp import _utils as pomdp_utils

            assert self.stat is not None
            self.stat.new_fsc_found(node.analysis_result.improving_value, ia, pomdp_utils.policy_size(self.colored_mdp, ia))

    def frontier(self) -> paynt.synthesizer.search_node.DepthFirst | paynt.synthesizer.search_node.BestFirst:
        """The open nodes of the search, in the order of the search strategy."""
        assert self.search in ("dfs", "best-first"), self.search
        assert self.best_first_key in ("bound", "estimate"), self.best_first_key
        if self.search == "dfs" or self.task.specification.optimality is None:
            return paynt.synthesizer.search_node.DepthFirst()
        return paynt.synthesizer.search_node.BestFirst(self.objective_promise, self.objective_tolerance)

    def signed(self, value: Any) -> float:
        """A value of the objective, signed so that higher is better."""
        optimality = self.task.specification.optimality
        assert optimality is not None
        return -float(value) if optimality.minimizing else float(value)

    def objective_promise(self, node: paynt.synthesizer.search_node.SearchNode) -> float:
        """The key of an open node, signed so that higher is better: the best case of its parent, or with eager evaluation its own (the one its children
        inherit); with best_first_key "estimate", the estimate of the value of its best design if there is one (see estimate_children); inf if unknown."""
        optimality = self.task.specification.optimality
        assert optimality is not None
        holder = node.children[0] if self.eager_evaluation and node.children else node
        bound = holder.parent_info.objective_bound if holder.parent_info is not None else None
        if bound is None or optimality.best_case_is_unknown(bound):
            return math.inf
        if self.best_first_key == "estimate" and node.estimate is not None:
            return node.estimate
        return self.signed(bound)

    def pseudocost(self, parameter: int) -> float:
        """The mean drop of the best case observed per share of the weight of parameter lost, the mean over every parameter if it has none yet, else 0."""
        for key in (parameter, None):
            total, count = self.pseudocosts.get(key, (0.0, 0))
            if count > 0:
                return total / count
        return 0.0

    def estimate_children(self, node: paynt.synthesizer.search_node.SearchNode, children: list[paynt.synthesizer.search_node.SearchNode]) -> None:
        """Estimate the value of the best design of node and of each of its children (best_first_key "estimate"), as MILP solvers estimate a node by the
        pseudocosts of its fractional variables.

        A design keeps one option of each parameter the scheduler of the best case of node uses with several, which loses the weight (see option_weights) of
        the others: the estimate is the best case less, for each such parameter, its pseudocost (see learn_pseudocost) times the share of its weight lost by
        keeping its heaviest option, or for the parameter split on, the heaviest option the child keeps. The children learn what their checks tell about it.
        Nothing is set if the best case is unknown or its scheduler cannot be read.
        """
        start = time.perf_counter()
        optimality = self.task.specification.optimality
        assert optimality is not None and node.analysis_result is not None
        result = node.analysis_result.optimality_result
        if not isinstance(result, paynt.specification.property_result.MdpOptimalityResult) or result.primary is None or result.primary_selection is None:
            return
        best_case = result.primary.optimistic_value
        if best_case is None or optimality.best_case_is_unknown(best_case) or not can_round(self.colored_mdp, optimality):
            return
        bound = self.signed(best_case)
        shares: dict[int, dict[int, float]] = {}
        for parameter, weights in option_weights(self.colored_mdp, self.task, node.mdp, result).items():
            total = sum(weight for weight, _ in weights.values())
            if total > 0:
                shares[parameter] = {option: weight / total for option, (weight, _) in weights.items()}
        rounding_loss = {parameter: 1 - max(share.values()) for parameter, share in shares.items()}
        node.estimate = bound - sum(self.pseudocost(parameter) * loss for parameter, loss in rounding_loss.items())
        for child in children:
            assert child.restrictions is not None
            _, parameter, options = child.restrictions
            if parameter in shares:
                loss = 1 - max((shares[parameter].get(option, 0.0) for option in options), default=0.0)
            else:
                used = result.primary_selection[parameter]
                loss = 0.0 if not used or any(option in options for option in used) else 1.0
            child.estimate = node.estimate + self.pseudocost(parameter) * (rounding_loss.get(parameter, 0.0) - loss)
            child.split_loss = (parameter, loss, bound)
        self.estimate_time += time.perf_counter() - start

    def learn_pseudocost(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        """Learn from the best case of a node just checked how much the best case drops per share of the weight of the parameter split on lost (see
        estimate_children)."""
        if node.split_loss is None:
            return
        parameter, loss, parent_bound = node.split_loss
        node.split_loss = None
        optimality = self.task.specification.optimality
        assert optimality is not None and node.analysis_result is not None
        result = node.analysis_result.optimality_result
        # a small share says little
        if loss < 0.05 or not isinstance(result, paynt.specification.property_result.MdpOptimalityResult) or result.primary is None:
            return
        best_case = result.primary.optimistic_value
        if best_case is None or optimality.best_case_is_unknown(best_case):
            return
        drop = max(parent_bound - self.signed(best_case), 0.0) / loss
        for key in (parameter, None):
            total, count = self.pseudocosts.get(key, (0.0, 0))
            self.pseudocosts[key] = (total + drop, count + 1)
        self.search_counters["pseudocost samples"] += 1

    def split_score_factor(self, parameter: int) -> float:
        """learned_splitter: the drop of the best case per unit of score of the splits of parameter, against that of all splits; 1 until it has 4."""
        drops, scores, count = self.split_drops.get(parameter, (0.0, 0.0, 0))
        all_drops, all_scores, _ = self.split_drops.get(None, (0.0, 0.0, 0))
        if count < 4 or drops <= 0 or scores <= 0 or all_drops <= 0:
            return 1.0
        return (drops / scores) / (all_drops / all_scores)

    def learn_split(self, node: paynt.synthesizer.search_node.SearchNode) -> None:
        """learned_splitter: learn from the best case of a node just checked how much the split that made it lowered the best case."""
        prediction, node.split_prediction = node.split_prediction, None
        optimality = self.task.specification.optimality
        if prediction is None or optimality is None or node.parent_info is None or node.analysis_result is None:
            return
        parameter, score = prediction
        parent_bound = node.parent_info.objective_bound
        result = node.analysis_result.optimality_result
        if score <= 0 or parent_bound is None or optimality.best_case_is_unknown(parent_bound):
            return
        if not isinstance(result, paynt.specification.property_result.MdpOptimalityResult) or result.primary is None:
            return
        best_case = result.primary.optimistic_value
        if best_case is None or optimality.best_case_is_unknown(best_case):
            return
        drop = max(self.signed(parent_bound) - self.signed(best_case), 0.0)
        # an infinite best case (e.g. every design of the child has an infinite reward) gives no rate to learn from
        if not math.isfinite(drop):
            return
        for key in (parameter, None):
            drops, scores, count = self.split_drops.get(key, (0.0, 0.0, 0))
            self.split_drops[key] = (drops + drop, scores + score, count + 1)
        self.search_counters["split drop samples"] += 1

    def objective_tolerance(self, best: float) -> float:
        optimality = self.task.specification.optimality
        assert optimality is not None
        if optimality.optimum is None:
            # no optimum yet: plunge to find one
            return math.inf
        if not math.isfinite(best):
            return 0.0
        optimum = -float(optimality.optimum) if optimality.minimizing else float(optimality.optimum)
        return self.plunge * max(best - optimum, 0.0)

    def cannot_improve(self, node: paynt.synthesizer.search_node.SearchNode) -> bool:
        """Whether no design of the node can improve the optimum, by the best case it inherits (see ParentInfo.objective_bound)."""
        optimality = self.task.specification.optimality
        if optimality is None or optimality.optimum is None or node.parent_info is None:
            return False
        bound = node.parent_info.objective_bound
        return bound is not None and not optimality.best_case_is_unknown(bound) and not optimality.satisfies_threshold(bound)

    def synthesize_one(self, node: paynt.synthesizer.search_node.SearchNode) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        nodes = self.frontier()
        estimating = isinstance(nodes, paynt.synthesizer.search_node.BestFirst) and self.best_first_key == "estimate"
        if isinstance(nodes, paynt.synthesizer.search_node.BestFirst) and self.eager_evaluation:
            self.synthesize_one_eagerly(node, nodes, estimating)
        else:
            nodes.push([node])
            while nodes:
                if self.resource_limit_reached():
                    self.stop_with_unexplored(nodes.open_nodes())
                    break
                node = nodes.pop()
                if self.lazy_pruning and self.cannot_improve(node):
                    self.search_counters["pruned by an inherited bound"] += 1
                    self.explore(node.parameter_space)
                    continue
                self.verify_parameter_space(node)
                self.update_optimum(node)
                self.learn_pseudocost(node)
                self.learn_split(node)
                if not self.task.specification.has_optimality and self.best_assignment is not None:
                    break
                # break
                assert node.analysis_result is not None
                if node.analysis_result.can_improve is False:
                    self.explore(node.parameter_space)
                    continue
                # undecided
                children = self.split_undecided_space(node)
                if estimating:
                    self.estimate_children(node, children)
                nodes.push(children)
        self.search_counters["largest frontier"] = max(self.search_counters["largest frontier"], nodes.max_size)
        if estimating:
            self.search_counters["estimate ms"] = round(1000 * self.estimate_time)
        return self.best_assignment

    def synthesize_one_eagerly(self, root: paynt.synthesizer.search_node.SearchNode, nodes: paynt.synthesizer.search_node.BestFirst, estimating: bool) -> None:
        """synthesize_one with eager_evaluation: exploring a node checks all its children, and each one that is undecided is split right away and waits, with
        its children, by its own best case (or estimate)."""
        pending = [root]
        while True:
            checked: list[paynt.synthesizer.search_node.SearchNode] = []
            for index, node in enumerate(pending):
                if self.resource_limit_reached():
                    waiting = checked + nodes.open_nodes()
                    self.stop_with_unexplored(pending[index:] + [child for parent in waiting for child in parent.children or []])
                    return
                node.unpark()
                if self.lazy_pruning and self.cannot_improve(node):
                    self.search_counters["pruned by an inherited bound"] += 1
                    self.explore(node.parameter_space)
                    continue
                self.verify_parameter_space(node)
                self.update_optimum(node)
                self.learn_pseudocost(node)
                self.learn_split(node)
                assert node.analysis_result is not None
                if node.analysis_result.can_improve is False:
                    self.explore(node.parameter_space)
                    continue
                node.children = self.split_undecided_space(node)
                if estimating:
                    self.estimate_children(node, node.children)
                for child in node.children:
                    child.park()
                # the children's snapshot keeps the selected choices as their hint until the node leaves the dive (see BestFirst.push)
                node.mdp = node.analysis_result = node.selected_choices = None
                checked.append(node)
            if checked:
                # the most promising last, which the dive takes first
                checked.sort(key=self.objective_promise)
                nodes.push(checked)
            if not nodes:
                return
            node = nodes.pop()
            assert node.children is not None
            if self.lazy_pruning and self.cannot_improve(node.children[0]):
                # its own best case no longer beats the optimum
                self.search_counters["pruned by an inherited bound"] += 1
                self.explore(node.parameter_space)
                pending = []
            else:
                pending, node.children = node.children, None

    def stop_with_unexplored(self, nodes: list[paynt.synthesizer.search_node.SearchNode]) -> None:
        """The search stops with the nodes left unexplored: record the best value of the objective their designs may have."""
        optimality = self.task.specification.optimality
        if optimality is not None:
            self.unexplored_bound = paynt.synthesizer.search_node.SearchNode.objective_bound(nodes, optimality.minimizing)

    def split_undecided_space(self, node: paynt.synthesizer.search_node.SearchNode) -> list[paynt.synthesizer.search_node.SearchNode]:
        """Overridable hook: the default just delegates to the shared split_parameter_space free function."""
        objective = self.task.specification.optimality is not None
        score_factor = self.split_score_factor if self.learned_splitter and objective else None
        children = split_parameter_space(
            self.colored_mdp, self.task, node, self.order_children and not objective, self.binary_split if objective else None, score_factor
        )
        self.search_counters["splits"] += 1
        self.search_counters["split children"] += len(children)
        return children
