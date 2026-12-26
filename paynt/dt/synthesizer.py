from __future__ import annotations

from typing import Any, cast

import paynt.task
import paynt.dt.task
import paynt.dt.factory
import paynt.dt._utils
import paynt.dt.decision_tree
import paynt.synthesizer.statistic
import paynt.utils.error_handling
import paynt.utils.timer
import paynt.model.model
import paynt.specification.bounds

import paynt.dt.result
import paynt.pomdp.fsc
from paynt.dt.synthesizer_ar_dt import SynthesizerARDt

from ._utils import DT_INNER_METHODS, make_inner_synthesizer, simplify_tree

import os
import json

import logging

logger = logging.getLogger(__name__)


def _choose_solver_for_dt_task(build_task: paynt.dt.task.DtTask) -> str:
    if build_task.has_scheduler_to_map:
        return "dtmap"
    return "dtpaynt"


def _run_dt_map_scheduler(
    cmdp_factory_dt: paynt.dt.factory.DtColoredMdpFactory, task: paynt.task.SynthesisTask, scheduler: Any, tree_depth: int, method: str = "ar"
) -> paynt.dt.result.DtResult:
    """Helper function to map a scheduler to a decision tree using the DTMap algorithm.

    Returns a tuple (success, decision_tree).

    :param method: see DtSynthesizer; only "ar" maps a scheduler
    """
    state_to_choice = paynt.model.model.ModelIndex.scheduler_choices(
        scheduler, cmdp_factory_dt.underlying_mdp, list(range(cmdp_factory_dt.underlying_mdp.nr_choices))
    )
    state_to_choice = paynt.model.model.ModelIndex.discard_unreachable_choices(
        cmdp_factory_dt.underlying_mdp, cmdp_factory_dt.choice_destinations, state_to_choice
    )
    choices = paynt.model.model.ModelIndex.state_to_choice_to_choices(cmdp_factory_dt.underlying_mdp, state_to_choice)

    dt_synthesizer = DtSynthesizer(cmdp_factory_dt, task, method=method)
    dt_synthesizer.map_scheduler(choices, tree_depth=tree_depth)

    simplify_tree(dt_synthesizer.best_tree, dt_synthesizer.colored_mdp.feature_info)

    return paynt.dt.result.DtResult(
        success=dt_synthesizer.best_tree is not None,
        value=dt_synthesizer.best_tree_value,
        tree=dt_synthesizer.best_tree,
        fsc=dt_synthesizer.best_tree_fsc(),
        undecided=dt_synthesizer.undecided,
        stopped_by=dt_synthesizer.stopped_by,
    )


def _run_dtpaynt(
    cmdp_factory_dt: paynt.dt.factory.DtColoredMdpFactory, task: paynt.task.SynthesisTask, tree_depth: int, timeout: int | None = None, method: str = "ar"
) -> paynt.dt.result.DtResult:
    dt_synthesizer = DtSynthesizer(cmdp_factory_dt, task, method=method)
    dt_synthesizer.synthesize_tree(tree_depth, timeout=timeout)

    simplify_tree(dt_synthesizer.best_tree, dt_synthesizer.colored_mdp.feature_info)

    assert dt_synthesizer.stat is not None
    return paynt.dt.result.DtResult(
        success=dt_synthesizer.best_tree is not None,
        value=dt_synthesizer.best_tree_value,
        tree=dt_synthesizer.best_tree,
        fsc=dt_synthesizer.best_tree_fsc(),
        undecided=dt_synthesizer.undecided,
        stopped_by=dt_synthesizer.stopped_by,
        optimum_bounds=dt_synthesizer.stat.synthesizer.optimum_bounds(),
    )


class DtSynthesizer:
    """Outer driver: repeatedly re-unfolds the decision tree at different depths (DtColoredMdpFactory.reset_tree builds a fresh unfolding and coloring each
    time) and runs an inner search engine, a fresh instance for each depth, against each unfolding, keeping the best tree found so far across depths.

    :param method: the inner engine -- "ar" (default), SynthesizerARDt over ColoringSmt; or "smpmc", SynthesizerSMPMC over the tree's ColoringGeneral (see
        paynt.dt.coloring_general). Mapping a scheduler (map_scheduler) supports only "ar".
    """

    def __init__(
        self,
        colored_mdp_factory: paynt.dt.factory.DtColoredMdpFactory,
        task: paynt.task.SynthesisTask,
        initial_depth: int | None = None,
        method: str = "ar",
    ):
        paynt.utils.error_handling.require_supported_method(method, DT_INNER_METHODS, "decision-tree synthesis")
        paynt.utils.error_handling.require_floating_point(task.use_exact, "decision-tree synthesis")
        if method == "ar":
            paynt.utils.error_handling.require_no_step_bounds(
                task.specification,
                "decision-tree synthesis with --engine ar",
                "AR needs Storm's best scheduler of an MDP, and " + paynt.utils.error_handling.NO_SCHEDULER_FOR_STEP_BOUNDS,
                "use --engine smpmc",
            )
        self.colored_mdp_factory = colored_mdp_factory
        self.task = task
        self.method = method
        # sound mode: the trees whose verdict the bounds leave open, from every depth tried (see Synthesizer.record_undecided)
        self.undecided: list[Any] = []
        # build_task is Optional at the type level (a factory can be constructed before its DtTask is known),
        # but DtSynthesizer always needs one already attached by construction time.
        assert colored_mdp_factory.build_task is not None
        self.build_task: paynt.dt.task.DtTask = colored_mdp_factory.build_task
        if self.build_task.scheduler_path is not None or self.build_task.has_scheduler_to_map:
            paynt.utils.error_handling.require_method_ar(
                method, "mapping a scheduler to a tree", "it is one query of AR's coloring whether some tree makes the scheduler's choices, not a search"
            )

        self.colored_mdp = colored_mdp_factory.reset_tree(initial_depth if initial_depth is not None else self.build_task.tree_depth, general=(method != "ar"))
        self.best_tree: paynt.dt.decision_tree.DecisionTree | None = None
        self.best_tree_value: Any = None
        # the statistic of the last search, counting in the earlier ones (see count_search)
        self.stat: paynt.synthesizer.statistic.Statistic | None = None
        # what stopped the search for a tree before it finished, None if it finished (see paynt.result.Result.stopped_by)
        self.stopped_by: str | None = None
        # whether the last search was of the trees of the depth asked for, which contain the smaller ones
        self.searched_the_depth = False

    # whether the summary of the last search, counting in the earlier ones, is the summary of the run: yes for the trees of increasing depth, which
    # contain the smaller ones
    searches_cover_the_run = True

    @property
    def method_name(self) -> str:
        return "AR (decision tree)" if self.method == "ar" else f"{self.method} (decision tree)"

    def count_search(self, stat: paynt.synthesizer.statistic.Statistic, label: str | None = None) -> None:
        """Count a search of the run into the statistic of the run, reporting it in one line if there may be more searches."""
        if label is not None:
            logger.info(stat.search_line(label))
        if self.stat is not None:
            stat.include(self.stat)
        self.stat = stat

    @property
    def scheduler_value_name(self) -> str:
        """What the value of the best scheduler of the MDP is: for a POMDP, a bound that a tree over its observations need not reach."""
        if not self.colored_mdp_factory.is_pomdp:
            return "optimal scheduler"
        return "MDP lower bound" if self.task.get_property().minimizing else "MDP upper bound"

    def memory_node_trees(self) -> list[paynt.dt.decision_tree.DecisionTreeNode] | None:
        """The tree of each memory node in the best tree, with fsc_with_trees; None otherwise."""
        factory = self.colored_mdp_factory
        if self.best_tree is None or factory.memory_split_levels == 0:
            return None
        assert factory.memory_variable_index is not None and factory.pomdp_tree_info is not None
        return paynt.dt._utils.memory_node_subtrees(self.best_tree, factory.memory_variable_index, factory.pomdp_tree_info.memory_size)

    def best_tree_string(self) -> str:
        """The best tree, or with fsc_with_trees the tree of each memory node."""
        assert self.best_tree is not None
        factory = self.colored_mdp_factory
        if factory.memory_split_levels == 0:
            return self.best_tree.to_string()
        assert factory.memory_variable_index is not None and factory.pomdp_tree_info is not None
        output = self.best_tree.copy()
        output.normalize_boolean_variable_nodes_for_output()
        subtrees = paynt.dt._utils.memory_node_subtrees(output, factory.memory_variable_index, factory.pomdp_tree_info.memory_size)
        return "".join(
            f"memory node {node}:\n" + subtree.to_string(output.variables, output.action_labels, indent_level=1) for node, subtree in enumerate(subtrees)
        )

    def best_tree_fsc(self) -> paynt.pomdp.fsc.FscFactored | None:
        """The FSC of the best tree over a POMDP, None for a tree over an MDP or without a tree."""
        pomdp_info = self.colored_mdp_factory.pomdp_tree_info
        if self.best_tree is None or pomdp_info is None:
            return None
        return paynt.dt._utils.tree_to_fsc(self.best_tree, pomdp_info, cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info))

    def summary_details(self, optimal_value: Any, baseline_value: Any = None, baseline: str = "random") -> list[str]:
        """The lines on the tree found that the summary adds under the result."""
        if self.best_tree is None:
            return ["no admissible tree found"]
        rounded = paynt.synthesizer.statistic.Statistic.rounded
        subtrees = self.memory_node_trees()
        if subtrees is None:
            nodes = len(self.best_tree.collect_nonterminals())
            tree = f"tree: depth {self.best_tree.get_depth()}, {nodes} decision {'node' if nodes == 1 else 'nodes'}"
        else:
            nodes = sum(subtree.num_decision_nodes() for subtree in subtrees)
            depth = max(subtree.get_depth() for subtree in subtrees)
            tree = f"trees of {len(subtrees)} memory nodes: depth {depth}, {nodes} decision {'node' if nodes == 1 else 'nodes'}"
        values = f"{self.scheduler_value_name}: {rounded(optimal_value)}"
        if self.task.specification.has_optimality:
            tree += f", value {rounded(self.best_tree_value)}"
            if baseline_value is not None:
                relative = self.compute_normalized_value(self.best_tree_value, optimal_value, baseline_value)
                values += f", {baseline} scheduler: {rounded(baseline_value)}, relative value of the tree: {rounded(relative)}"
        return [tree, values]

    def print_summary(self, run_time: float, details: list[str], optimum_bounds: paynt.specification.bounds.Bounds | None = None) -> None:
        """Print the one summary of the run."""
        if self.stat is not None and self.searches_cover_the_run:
            self.stat.run_time = run_time
            self.stat.details = details
            self.stat.stopped_by = self.stopped_by
            self.stat.optimum_bounds = optimum_bounds
            self.stat.print()
            return
        if self.stopped_by is not None:
            details = ["search stopped early", *details]
        run = f"method: {self.method_name}, synthesis time: {round(run_time, 2)} s\n"
        if self.stat is not None:
            run += self.stat.get_summary_counts()
        sections = [paynt.synthesizer.statistic.specification_summary(self.task.specification), run, "\n".join(details)]
        logger.info(f"\n{paynt.synthesizer.statistic.summary_block(sections)}")

    def compute_normalized_value(self, value: float, opt: float, random: float) -> float:
        return (value - random) / (opt - random) if opt - random != 0 else 1.0

    def export_decision_tree(self, decision_tree: paynt.dt.decision_tree.DecisionTree, export_filename_base: str) -> None:
        tree = decision_tree.to_graphviz()
        tree_filename = export_filename_base + ".dot"
        directory = os.path.dirname(tree_filename)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(tree_filename, "w") as file:
            file.write(tree.source)
        logger.info(f"exported decision tree to {tree_filename}")

        tree_visualization_filename = export_filename_base + ".png"
        tree.render(export_filename_base, format="png", cleanup=True)  # using export_filename_base since graphviz appends .png by default
        logger.info(f"exported decision tree visualization to {tree_visualization_filename}")

        tree_string_filename = export_filename_base + ".txt"
        with open(tree_string_filename, "w") as file:
            file.write(decision_tree.to_string())
        logger.info(f"exported decision tree string to {tree_string_filename}")

    def synthesize_tree(self, depth: int, timeout: int | None = None) -> None:
        self.colored_mdp = self.colored_mdp_factory.reset_tree(depth, general=(self.method != "ar"))
        synthesizer = make_inner_synthesizer(self.method, self.colored_mdp, self.task)
        synthesizer.synthesize(keep_optimum=True, timeout=timeout, print_stats=False)
        assert synthesizer.stat is not None
        self.count_search(synthesizer.stat)
        self.stopped_by = synthesizer.stopped_by
        self.searched_the_depth = True
        self.undecided += synthesizer.undecided
        if synthesizer.best_assignment is not None:
            info = cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info)
            info.decision_tree.root.associate_assignment(synthesizer.best_assignment)
            self.best_tree = info.decision_tree
            self.best_tree_value = synthesizer.best_assignment_value

    def synthesize_tree_sequence(
        self, opt_result_value: float, overall_timeout: float | None = None, max_depth: int | None = None, break_if_found: bool = False
    ) -> None:
        self.best_tree = self.best_tree_value = None
        self.stat = None
        self.stopped_by = None

        if max_depth is None:
            max_depth = self.build_task.tree_depth + 1
        if overall_timeout is None:
            assert paynt.utils.timer.GlobalTimer.global_timer is not None
            global_timeout = paynt.utils.timer.GlobalTimer.global_timer.time_limit_seconds
            if global_timeout is None:
                # TODO this should probably not be the default behaviour, we want to run the synthesis
                # indefinitely if the user does not give us a timeout
                global_timeout = 900
            overall_timeout = global_timeout
            tree_sequence_timer = None
        else:
            tree_sequence_timer = paynt.utils.timer.Timer(overall_timeout)
            tree_sequence_timer.start()
        depth_timeout = overall_timeout / 2 / (max_depth - 1) if max_depth > 1 else overall_timeout
        best_assignment: Any = None
        for depth in range(max_depth):
            self.colored_mdp = self.colored_mdp_factory.reset_tree(depth, general=(self.method != "ar"))
            info = cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info)
            synthesizer = make_inner_synthesizer(self.method, self.colored_mdp, self.task)
            best_assignment_old = best_assignment

            parameter_space = self.colored_mdp.parameter_space
            node = synthesizer.search_node_type(parameter_space)
            node.constraint_indices = list(range(len(self.task.specification.constraints)))
            synthesizer.explored = 0
            synthesizer.stat = paynt.synthesizer.statistic.Statistic(synthesizer)
            synthesizer.stat.start(parameter_space)
            timeout = depth_timeout if depth < max_depth - 1 else overall_timeout / 2  # second half of the time for the last depth
            synthesizer.synthesis_timer = paynt.utils.timer.Timer(timeout)
            synthesizer.synthesis_timer.start()
            nodes = [node]

            if self.best_tree is not None:
                # the designs that follow the best tree of the smaller depth first, then the others
                hint_space = parameter_space.copy()
                info.decision_tree.root.apply_hint(hint_space, self.best_tree.root)
                nodes = [synthesizer.search_node_type(space) for space in paynt.dt._utils.hint_first(parameter_space, hint_space, info)]
                for hinted in nodes:
                    hinted.constraint_indices = list(node.constraint_indices)

            for n in nodes:
                synthesizer.synthesize_one(n)
            synthesizer.stat.finished_synthesis()
            synthesizer.synthesis_timer = None
            self.undecided += synthesizer.undecided

            best_assignment = synthesizer.best_assignment

            new_assignment_synthesized = best_assignment is not None and best_assignment != best_assignment_old
            if new_assignment_synthesized:
                logger.info("printing synthesized assignment below:")
                logger.info(best_assignment)

                if best_assignment is not None and best_assignment.size == 1:
                    dtmc = self.colored_mdp.build_assignment(best_assignment)
                    result = dtmc.check_specification(self.task.specification)
                    logger.info(f"double-checking specification satisfiability: {result}")

            self.count_search(synthesizer.stat, f"tree depth {depth}")
            synthesizer.stat.searches = f"tree depths searched: 0 to {depth}"
            self.stopped_by = synthesizer.stopped_by
            self.searched_the_depth = depth == max_depth - 1
            if new_assignment_synthesized:
                self.best_tree = info.decision_tree
                self.best_tree.root.associate_assignment(best_assignment)
                self.best_tree_value = synthesizer.best_assignment_value

                if (
                    break_if_found
                    or (opt_result_value != 0 and abs((synthesizer.best_assignment_value - opt_result_value) / opt_result_value) < 1e-3)
                    or (opt_result_value == 0 and synthesizer.best_assignment_value < 1e-3)
                ):
                    break

            # after the last depth, the search has finished
            if depth < max_depth - 1 and (synthesizer.resource_limit_reached() or tree_sequence_timer is not None and tree_sequence_timer.time_limit_reached()):
                self.stopped_by = synthesizer.stopped_by or "the time limit"
                break

    def map_scheduler(self, scheduler_choices: Any, tree_depth: int | None = None) -> None:
        """Find the shallowest tree, up to tree_depth, that makes exactly the given scheduler's choices.

        Each depth is one satisfiability query, whether some tree of that depth is consistent with the scheduler, answered by ColoringSmt (through
        SynthesizerARDt, which also checks the tree found). There is no search, so no inner engine other than AR is involved.
        """
        if tree_depth is None:
            tree_depth = self.build_task.tree_depth
        self.stopped_by = None
        for depth in range(tree_depth + 1):
            self.colored_mdp = self.colored_mdp_factory.reset_tree(depth, enable_harmonization=False)
            synthesizer = SynthesizerARDt(self.colored_mdp, self.task)
            node = synthesizer.search_node_type(self.colored_mdp.parameter_space.copy())
            node.analysis_result = synthesizer.build_unsat_result()
            node.mdp, node.selected_choices = self.colored_mdp.build(node.parameter_space)
            consistent, parameter_selection = self.colored_mdp.are_choices_consistent(scheduler_choices, node.parameter_space)
            if consistent:
                synthesizer.verify_parameter_selection(node, parameter_selection)
                if synthesizer.best_assignment is not None:
                    info = cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info)
                    self.best_tree = info.decision_tree
                    self.best_tree.root.associate_assignment(synthesizer.best_assignment)
                    self.best_tree_value = synthesizer.best_assignment_value
                    break

            if depth < tree_depth and synthesizer.resource_limit_reached():
                self.stopped_by = synthesizer.stopped_by
                break

    @paynt.task.runs_on_specification_copy
    def run(self, optimum_threshold: Any = None) -> paynt.dt.result.DtResult:
        run_timer = paynt.utils.timer.Timer()
        run_timer.start()
        self.stat = None
        self.stopped_by = None
        scheduler_choices = None
        if self.build_task.scheduler_path is None:
            paynt_mdp = paynt.model.model.Mdp(self.colored_mdp.underlying_mdp)
            mc_result = paynt_mdp.model_check_property(self.task.get_property())
        else:
            opt_result_value = None
            with open(self.build_task.scheduler_path) as f:
                scheduler_json = json.load(f)
            scheduler_choices, scheduler_json_relevant = paynt.dt._utils.scheduler_json_to_choices(
                self.colored_mdp, scheduler_json, discard_unreachable_states=True
            )

            submdp = self.colored_mdp.build_from_choice_mask(scheduler_choices)
            mc_result = submdp.model_check_property(self.task.get_property())
        opt_result_value = mc_result.value
        logger.info(f"the {self.scheduler_value_name} has value: {opt_result_value}")

        info = cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info)
        random_result_value = None
        if paynt.dt._utils.DONT_CARE_ACTION_LABEL in info.action_labels:
            random_choices = paynt.dt._utils.get_random_choices(self.colored_mdp)
            submdp_random = self.colored_mdp.build_from_choice_mask(random_choices)
            mc_result_random = submdp_random.model_check_property(self.task.get_property())
            random_result_value = mc_result_random.value
            logger.info(f"the random scheduler has value: {random_result_value}")

        self.best_tree = self.best_tree_value = None
        if scheduler_choices is not None:
            self.map_scheduler(scheduler_choices)
        else:
            if self.task.specification.optimality is not None:
                epsilon = 1e-1
                mc_result_positive = opt_result_value > 0
                if self.task.specification.optimality.maximizing == mc_result_positive:
                    epsilon *= -1
            # equivalent to Synthesizer.set_optimality_threshold, inlined since this outer driver isn't a
            # Synthesizer subclass itself (only the inner SynthesizerARDt engines it constructs are)
            if self.task.specification.optimality is not None and optimum_threshold is not None:
                self.task.specification.optimality.update_optimum(optimum_threshold)

            if not self.build_task.tree_enumeration:
                self.synthesize_tree(self.build_task.tree_depth)
            else:
                self.synthesize_tree_sequence(opt_result_value)

        info = cast(paynt.dt._utils.DtInfo, self.colored_mdp.feature_info)
        if self.best_tree is not None:
            relevant_state_valuations = [info.relevant_state_valuations[state] for state in info.state_is_relevant_bv]
            self.best_tree.simplify(relevant_state_valuations)
            logger.info(f"printing the synthesized tree below:\n{self.best_tree_string()}")
            if self.task.export_synthesis_filename_base is not None:
                self.export_decision_tree(self.best_tree, self.task.export_synthesis_filename_base)
        optimum_bounds = self.tree_bounds(opt_result_value) if scheduler_choices is None else None
        self.print_summary(run_timer.read(), self.summary_details(opt_result_value, random_result_value), optimum_bounds)

        return paynt.dt.result.DtResult(
            success=self.best_tree is not None,
            value=self.best_tree_value,
            tree=self.best_tree,
            fsc=self.best_tree_fsc(),
            undecided=self.undecided,
            stopped_by=self.stopped_by,
            optimum_bounds=optimum_bounds,
        )

    def tree_bounds(self, scheduler_value: Any) -> paynt.specification.bounds.Bounds | None:
        """The bounds known on the value of the best tree of the depth asked for: those of the last search if it searched that depth, and the value of the
        optimal scheduler, scheduler_value, which no tree beats.

        None without an objective.
        """
        optimality = self.task.specification.optimality
        if optimality is None:
            return None
        better, worse = (min, max) if optimality.minimizing else (max, min)
        found = optimality.optimum
        other = scheduler_value
        bounds = self.stat.synthesizer.optimum_bounds() if self.searched_the_depth and self.stat is not None else None
        if bounds is not None:
            search_other = bounds.lower if optimality.minimizing else bounds.upper
            if search_other is not None:
                other = worse(search_other, scheduler_value)
        if found is not None:
            other = better(other, found)
            return paynt.specification.bounds.Bounds(other, found) if optimality.minimizing else paynt.specification.bounds.Bounds(found, other)
        return paynt.specification.bounds.Bounds(other, None) if optimality.minimizing else paynt.specification.bounds.Bounds(None, other)
