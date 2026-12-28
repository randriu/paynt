from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import paynt.colored_mdp
import paynt.task
import paynt.result
import paynt.parameter_space.parameter_space
import paynt.specification.bounds
import paynt.specification.property
import paynt.synthesizer.forall
import paynt.synthesizer.statistic
import paynt.synthesizer.search_node
import paynt.utils.error_handling
import paynt.utils.timer

import logging

logger = logging.getLogger(__name__)


@dataclass
class ParameterSpaceEvaluation:
    """Result associated with a parameter space (subspace) after its evaluation."""

    parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
    value: Any
    sat: bool | None
    policy: Any
    selected_choices: Any = None


class Synthesizer:
    @staticmethod
    def for_method(colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask, method: str) -> Synthesizer:
        """Feature-agnostic dispatch: knows only the generic algorithms, never imports a specific feature package.

        Every driver builds its engines here, so what an engine cannot do is refused in one place.

        AR and Hybrid are rejected for a colored MDP with a general coloring (see ColoredMdp.has_general_coloring). The parameters that task.forall_pattern
        matches become universally quantified (see paynt.synthesizer.forall).
        """
        # hiding imports here to avoid mutual top-level imports
        import paynt.synthesizer.synthesizer_onebyone
        import paynt.synthesizer.synthesizer_ar
        import paynt.synthesizer.synthesizer_ar_robust
        import paynt.synthesizer.synthesizer_cegis
        import paynt.synthesizer.synthesizer_hybrid
        import paynt.synthesizer.smpmc

        if method in ("ar", "hybrid"):
            paynt.utils.error_handling.require_pair_list_coloring(colored_mdp.coloring, f"engine {method!r}", "use --engine onebyone, cegis or smpmc")
        sound = paynt.specification.property.Property.sound
        if colored_mdp.feature_kind == "posmg":
            paynt.utils.error_handling.require_unsound_mode(sound, "stochastic games", "PAYNT's game model checker gives no bounds")
        paynt.utils.error_handling.require_sketch_kind_for_conditional(task.specification, colored_mdp.feature_kind)
        if task.forall_pattern is not None:
            paynt.synthesizer.forall.select_forall_parameters(colored_mdp, task.forall_pattern)
        if colored_mdp.forall_parameters:
            paynt.utils.error_handling.require_robust_search_options(task, method, sound)
        paynt.utils.error_handling.require_robust_result_to_verify(task.verify_robust, method, bool(colored_mdp.forall_parameters))
        if method not in ("ar", "hybrid"):
            paynt.utils.error_handling.require_search_settings_read(task.ar_settings, (), f"engine {method!r}")

        if method == "onebyone":
            return paynt.synthesizer.synthesizer_onebyone.SynthesizerOneByOne(colored_mdp, task)
        if method == "ar":
            if colored_mdp.forall_parameters and colored_mdp.feature_kind != "posmg":
                # a game's opponent is bounded by the game instead, see SynthesizerAR.check_specification
                return paynt.synthesizer.synthesizer_ar_robust.SynthesizerARRobust(colored_mdp, task)
            return paynt.synthesizer.synthesizer_ar.SynthesizerAR(colored_mdp, task)
        if method == "cegis":
            return paynt.synthesizer.synthesizer_cegis.SynthesizerCEGIS(colored_mdp, task)
        if method == "hybrid":
            return paynt.synthesizer.synthesizer_hybrid.SynthesizerHybrid(colored_mdp, task)
        if method == "smpmc":
            return paynt.synthesizer.smpmc.SynthesizerSMPMC(colored_mdp, task)
        raise paynt.utils.error_handling.InvalidInputError(f"unknown engine {method!r}")

    search_node_type = paynt.synthesizer.search_node.SearchNode

    def __init__(self, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask):
        self.colored_mdp = colored_mdp
        self.task = task
        # decides a design for every value of the universally quantified parameters, if there are any
        self.forall: paynt.synthesizer.forall.ForallChecker | None = None
        if colored_mdp is not None and colored_mdp.forall_parameters:
            self.forall = self.make_forall_checker()
        self.stat: paynt.synthesizer.statistic.Statistic | None = None
        self.synthesis_timer: paynt.utils.timer.Timer | None = None
        self.explored: int | None = None
        self.best_assignment: paynt.parameter_space.parameter_space.ParameterSpace | None = None
        self.best_assignment_value: Any = None
        # sound mode: the designs whose verdict Storm's bounds leave open and no refinement can decide, see record_undecided
        self.undecided: list[paynt.parameter_space.parameter_space.ParameterSpace] = []
        # what stopped the search before it finished (e.g. "the time limit"), None if it finished
        self.stopped_by: str | None = None
        # when the search stopped early: the best value of the objective a design not explored yet may have, None if unknown
        self.unexplored_bound: Any = None

    @property
    def method_name(self) -> str:
        """To be overridden."""
        raise NotImplementedError

    def make_forall_checker(self) -> paynt.synthesizer.forall.ForallChecker | None:
        """Overridable: SMPMC decides the universally quantified parameters itself."""
        return paynt.synthesizer.forall.ForallChecker(self.colored_mdp, self.task)

    def num_designs(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace) -> int:
        """The number of designs of parameter_space: of its full assignments, or with universally quantified parameters, of the values of the others."""
        if not self.colored_mdp.forall_parameters:
            return parameter_space.size
        return paynt.synthesizer.forall.num_designs(self.colored_mdp, parameter_space)

    def stop_at_limit(self, limit: str) -> None:
        """Record that the search stops at the limit ("time" or "memory") before it finished."""
        self.stopped_by = f"the {limit} limit"
        logger.info(f"{limit} limit reached, aborting...")

    def time_limit_reached(self) -> bool:
        if (self.synthesis_timer is not None and self.synthesis_timer.time_limit_reached()) or paynt.utils.timer.GlobalTimer.time_limit_reached():
            self.stop_at_limit("time")
            return True
        return False

    def time_remaining(self) -> float | None:
        """Seconds until time_limit_reached() turns true (negative once it has), or None if there is no time limit."""
        synthesis_remaining = None if self.synthesis_timer is None else self.synthesis_timer.time_remaining()
        limits = [remaining for remaining in (synthesis_remaining, paynt.utils.timer.GlobalTimer.time_remaining()) if remaining is not None]
        return min(limits) if limits else None

    def memory_limit_reached(self) -> bool:
        if paynt.utils.timer.GlobalMemoryLimit.limit_reached():
            self.stop_at_limit("memory")
            return True
        return False

    def interrupted(self) -> bool:
        """Whether the user asked the search to stop (SIGINT, see paynt.utils.timer.Interrupt)."""
        if paynt.utils.timer.Interrupt.requested:
            self.stopped_by = "SIGINT"
            return True
        return False

    def resource_limit_reached(self) -> bool:
        return self.interrupted() or self.time_limit_reached() or self.memory_limit_reached()

    def set_optimality_threshold(self, optimum_threshold: Any) -> None:
        if optimum_threshold is not None and self.task.specification.optimality is not None:
            self.task.specification.optimality.update_optimum(optimum_threshold)
            logger.debug(f"optimality threshold set to {optimum_threshold}")

    def explore(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace) -> None:
        assert self.explored is not None
        self.explored += parameter_space.size

    def record_undecided(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace) -> None:
        """Sound mode: the designs of parameter_space are left out undecided, neither accepted nor ruled out (see Property.sound)."""
        if any(parameter_space.is_subspace_of(known) for known in self.undecided):
            # Hybrid's AR may check again the designs its CEGIS has recorded
            return
        logger.debug(f"undecided: {parameter_space}")
        self.undecided.append(parameter_space)

    def optimum_bounds(self) -> paynt.specification.bounds.Bounds | None:
        """The bounds known on the optimum, None where unknown: the optimum found on one side; on the other, the threshold the other designs did not beat (the
        optimum widened by the optimality epsilon) and, if the search stopped before it finished, the best value a design not explored yet may have
        (unexplored_bound). As exact as model checking: sound only in sound mode.

        None if there is no objective or nothing is known.
        """
        optimality = self.task.specification.optimality
        if optimality is None:
            return None
        best = min if optimality.minimizing else max
        found = optimality.optimum
        other = None if found is None else optimality.threshold
        if self.stopped_by is not None:
            unexplored = self.unexplored_bound
            if unexplored is None or (isinstance(unexplored, float) and math.isinf(unexplored)):
                other = None
            else:
                other = unexplored if other is None else best(other, unexplored)
        if found is None and other is None:
            return None
        if optimality.minimizing:
            return paynt.specification.bounds.Bounds(other, found)
        return paynt.specification.bounds.Bounds(found, other)

    def _reset_best_assignment(self) -> None:
        """Shared by synthesize() (when not keep_optimum) and run() (which always resets, but only after capturing best_assignment/best_assignment_value into
        the Result it returns)."""
        self.best_assignment = None
        self.best_assignment_value = None
        self.task.specification.reset()

    def evaluate_all(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, prop: Any, keep_value_only: bool = False) -> list[Any]:
        """To be overridden."""
        raise NotImplementedError

    def export_evaluation_result(self, evaluations: list[Any], export_filename_base: str) -> None:
        """To be overridden."""
        raise NotImplementedError

    def evaluate(
        self,
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace | None = None,
        prop: Any = None,
        keep_value_only: bool = False,
        print_stats: bool = True,
    ) -> list[Any]:
        """Evaluate each member of the parameter space wrt the given property.

        :param parameter_space: if None, then the design space of the colored MDP will be used
        :param prop: if None, then the default property of the task will be used (assuming single-property specification)
        :param keep_value_only: if True, only value will be associated with the parameter space
        :param print_stats: if True, synthesis statistic will be printed
        :param export_filename_base: base filename used to export the evaluation results
        :returns: a list of (parameter_space,evaluation) pairs
        """
        if parameter_space is None:
            parameter_space = self.colored_mdp.parameter_space
        if prop is None:
            prop = self.task.get_property()

        self.stat = paynt.synthesizer.statistic.Statistic(self)
        self.explored = 0
        self.undecided = []
        self.stopped_by = None
        logger.info(f"evaluation initiated, design space: {parameter_space.size}")
        self.stat.start(parameter_space)
        evaluations = self.evaluate_all(parameter_space, prop, keep_value_only)
        self.stat.finished_evaluation(evaluations)
        logger.info("evaluation finished")

        if self.task.export_synthesis_filename_base is not None:
            self.export_evaluation_result(evaluations, self.task.export_synthesis_filename_base)

        if print_stats:
            self.stat.print()

        return evaluations

    def synthesize_one(self, node: paynt.synthesizer.search_node.SearchNode) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """To be overridden."""
        raise NotImplementedError

    def synthesize(
        self,
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace | None = None,
        optimum_threshold: Any = None,
        keep_optimum: bool = False,
        return_all: bool = False,
        print_stats: bool = True,
        timeout: int | None = None,
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        """
        :param parameter_space: parameter space (subspace) of assignments to search in
        :param optimum_threshold: known bound on the optimum value
        :param keep_optimum: if True, the optimality specification will not be reset upon finish
        :param return_all: if True and the synthesis returns a parameter space, all assignments will be
            returned instead of an arbitrary one
        :param print_stats: if True, synthesis stats will be printed upon completion
        :param timeout: synthesis time limit, seconds
        """
        if parameter_space is None:
            parameter_space = self.colored_mdp.parameter_space
        node = self.search_node_type(parameter_space)
        if node.constraint_indices is None:
            node.constraint_indices = list(range(len(self.task.specification.constraints)))

        self.set_optimality_threshold(optimum_threshold)
        self.undecided = []
        self.stopped_by = None
        self.unexplored_bound = None
        self.synthesis_timer = paynt.utils.timer.Timer(timeout)
        self.synthesis_timer.start()
        self.stat = paynt.synthesizer.statistic.Statistic(self)
        self.explored = 0
        self.stat.start(parameter_space)
        try:
            self.synthesize_one(node)
        except paynt.synthesizer.forall.Stopped as stop:
            # a design was being checked: it is left undecided
            self.stopped_by = stop.stopped_by
        if self.best_assignment is not None and self.num_designs(self.best_assignment) > 1 and not return_all:
            if self.colored_mdp.forall_parameters:
                self.best_assignment = paynt.synthesizer.forall.pick_design(self.colored_mdp, self.best_assignment)
            else:
                self.best_assignment = self.best_assignment.pick_any()
        self.stat.finished_synthesis()
        if self.best_assignment is not None:
            logger.info("printing synthesized assignment below:")
            logger.info(self.best_assignment)
        elif optimum_threshold is not None and self.task.specification.optimality is not None:
            logger.info(
                f"no assignment improving the given --optimum-threshold {optimum_threshold} was found -- either {optimum_threshold} is already at or "
                "within model checking precision of the optimum, or no assignment reaches it at all"
            )

        if self.best_assignment is not None and self.num_designs(self.best_assignment) == 1:
            if self.forall is not None and self.stopped_by is None:
                result = self.forall.check(self.best_assignment).result
                logger.info(f"double-checking specification satisfiability in the worst case: {result}")
            elif not self.colored_mdp.forall_parameters:
                dtmc = self.colored_mdp.build_assignment(self.best_assignment)
                result = dtmc.check_specification(self.task.specification)
                logger.info(f"double-checking specification satisfiability: {result}")

        if print_stats:
            self.stat.print()

        assignment = self.best_assignment
        if not keep_optimum:
            self._reset_best_assignment()

        return assignment

    @paynt.task.runs_on_specification_copy
    def run(self, optimum_threshold: Any = None) -> paynt.result.Result:
        assignment = self.synthesize(optimum_threshold=optimum_threshold, keep_optimum=True, print_stats=False)
        value = self.best_assignment_value
        selected_choices = fsc = None
        if assignment is not None and self.num_designs(assignment) == 1:
            from paynt.pomdp import _utils as pomdp_utils

            selected_choices = self.colored_mdp.selected_choices(assignment, self.task.specification)
            fsc = pomdp_utils.fsc_of_assignment(self.colored_mdp, assignment)
        result = paynt.result.Result(
            success=assignment is not None,
            value=value,
            assignment=assignment,
            selected_choices=selected_choices,
            undecided=list(self.undecided),
            stopped_by=self.stopped_by,
            optimum_bounds=self.optimum_bounds(),
            fsc=fsc,
            colored_mdp=self.colored_mdp,
        )
        assert self.stat is not None
        self.stat.details = self.finish_run(result)
        self.stat.print()
        self._reset_best_assignment()
        return result

    def finish_run(self, result: paynt.result.Result) -> list[str]:
        """What a run does after its search, before it prints its summary; to be overridden.

        :returns: the lines that the summary adds under the result
        """
        return []
