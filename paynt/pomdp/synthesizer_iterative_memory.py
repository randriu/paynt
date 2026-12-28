"""Shared outer loop logic for FSC synthesis features that repeatedly re-unfold at increasing memory sizes and run an engine against each unfolding, keeping the
best assignment found so far across memory sizes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import paynt.colored_mdp
import paynt.task
import paynt.parameter_space.parameter_space
import paynt.synthesizer.synthesizer
import paynt.synthesizer.statistic
import paynt.utils.timer
import paynt.result

import logging

logger = logging.getLogger(__name__)


class IterativeMemorySynthesizer:
    def __init__(self, colored_mdp_factory: Any, task: paynt.task.SynthesisTask, method: str = "ar") -> None:
        self.colored_mdp_factory = colored_mdp_factory
        # the factory itself holds no memory-size/colored_mdp state -- this is the one place that tracks it
        self.current_memory_size: int = colored_mdp_factory.build_task.memory_size
        self.colored_mdp = colored_mdp_factory.build()
        self.task = task
        # makes the engine that searches one unfolding
        self.synthesizer: Callable[[paynt.colored_mdp.ColoredMdp, paynt.task.SynthesisTask], paynt.synthesizer.synthesizer.Synthesizer] = (
            lambda colored_mdp, task: paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method)
        )
        # an engine that cannot search the unfoldings says so now, not after the first one
        self.synthesizer(self.colored_mdp, self.task)
        # the statistic of the last search, counting in the earlier ones (see synthesize)
        self.stat: paynt.synthesizer.statistic.Statistic | None = None
        # best assignment/value found so far across memory-size iterations -- strategy_iterative constructs a
        # fresh inner synthesizer per iteration and discards it, so this is the only place these survive once
        # a later, larger-memory iteration doesn't improve on an earlier one
        self.best_assignment: paynt.parameter_space.parameter_space.ParameterSpace | None = None
        self.best_assignment_value: Any = None
        self.best_memory_size: int | None = None
        # the unfolding of best_assignment, whose parameters only this one has (self.colored_mdp moves on to larger ones)
        self.best_colored_mdp: paynt.colored_mdp.ColoredMdp | None = None
        # what stopped the run: it searches ever larger memory sizes until a limit or SIGINT
        self.stopped_by: str | None = None

    def synthesize(
        self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, print_stats: bool = True
    ) -> paynt.parameter_space.parameter_space.ParameterSpace | None:
        synthesizer = self.synthesizer(self.colored_mdp, self.task)
        assignment = synthesizer.synthesize(parameter_space, keep_optimum=True, print_stats=print_stats)
        if assignment is not None:
            # keep_optimum=True means this only fires when the assignment genuinely improves on
            # self.task.specification.optimality's current (cross-iteration) optimum
            self.best_assignment = assignment
            self.best_assignment_value = synthesizer.best_assignment_value
            self.best_memory_size = self.current_memory_size
            self.best_colored_mdp = self.colored_mdp
        assert synthesizer.stat is not None
        if not print_stats:
            # one line for each memory size, one summary of the run at its end
            logger.info(synthesizer.stat.search_line(f"memory size {self.current_memory_size}"))
        if self.stat is not None:
            synthesizer.stat.include(self.stat)
        self.stat = synthesizer.stat
        return assignment

    def strategy_iterative(self) -> None:
        mem_size = self.colored_mdp_factory.build_task.memory_size
        self.stat = None
        self.stopped_by = None
        while True:
            if paynt.utils.timer.Interrupt.requested:
                self.stopped_by = "SIGINT"
            elif paynt.utils.timer.GlobalTimer.time_limit_reached():
                self.stopped_by = "the time limit"
            if self.stopped_by is not None:
                break
            logger.info(f"Synthesizing optimal k={mem_size} controller ...")

            if mem_size > self.current_memory_size:
                self.colored_mdp = self.colored_mdp_factory.set_imperfect_memory_size(mem_size)
                self.current_memory_size = mem_size

            self.synthesize(self.colored_mdp.parameter_space, print_stats=False)
            assert self.stat is not None
            self.stat.searches = f"memory sizes searched: {self.colored_mdp_factory.build_task.memory_size} to {mem_size}"
            # the search of this memory size stopped at a limit, which would stop the next one too
            self.stopped_by = self.stat.synthesizer.stopped_by

            mem_size += 1

    @paynt.task.runs_on_specification_copy
    def run(self, optimum_threshold: Any = None) -> paynt.result.Result:
        run_timer = paynt.utils.timer.Timer()
        run_timer.start()
        if optimum_threshold is not None and self.task.specification.optimality is not None:
            # kept across the memory sizes, like the optimum
            self.task.specification.optimality.update_optimum(optimum_threshold)
        self.strategy_iterative()
        result = self.build_result()
        result.stopped_by = self.stopped_by
        if self.stat is not None:
            self.stat.run_time = run_timer.read()
            self.stat.stopped_by = self.stopped_by
            if self.best_memory_size is not None:
                self.stat.details = [f"best controller found with memory size {self.best_memory_size}"]
            self.stat.print()
        return result

    def build_result(self) -> paynt.result.Result:
        return paynt.result.Result(
            success=self.best_assignment is not None,
            value=self.best_assignment_value,
            assignment=self.best_assignment,
            colored_mdp=self.best_colored_mdp,
        )
