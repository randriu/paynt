from __future__ import annotations

from typing import Any, TYPE_CHECKING

import stormpy

import paynt.utils.timer
import paynt.model.model
import paynt.specification.bounds
import paynt.specification.property

if TYPE_CHECKING:
    # synthesizer.py imports this module (for Statistic itself), so only import it for annotations to avoid
    # a circular import at runtime
    import paynt.synthesizer.synthesizer

import math

import logging

logger = logging.getLogger(__name__)

# zero approximation to avoid zero division exception
APPROX_ZERO = 0.000001


def safe_division(dividend: float, divisor: float) -> float:
    """Safe division of dividend by operand
    :param dividend: upper operand of the division
    :param divisor: lower operand of the division, may be zero
    :returns: safe value after division of approximated zero
    """
    try:
        return dividend / divisor
    except (ZeroDivisionError, ValueError):
        return dividend / APPROX_ZERO


SEPARATOR = "--------------------"


def summary_block(sections: list[str]) -> str:
    """The summary that a run prints once, at its end: the sections (blocks of lines) separated by an empty line."""
    body = "\n\n".join(section.strip("\n") for section in sections if section.strip("\n"))
    return f"{SEPARATOR}\nSynthesis summary:\n{body}\n{SEPARATOR}\n"


def specification_summary(specification: paynt.specification.property.Specification) -> str:
    lines = [f"constraint {i + 1}: {str(f)}" for i, f in enumerate(specification.constraints)]
    if specification.has_optimality:
        lines.append(f"optimality objective: {str(specification.optimality)}")
    return "\n".join(lines)


class Statistic:
    """General computation stats."""

    # parameters
    status_period_seconds = 3
    synthesis_timer_total = paynt.utils.timer.Timer()
    # the MDP checks of this process, and those that value iteration stopped at the iteration cap before it converged (see Property.read_bounds); a run
    # reports what it added
    mdp_checks = 0
    mdp_checks_stopped_by_cap = 0
    # --certify: the checks of this process given a Storm certificate, and those whose certificate was invalid (see Property.model_check)
    certified_checks = 0
    invalid_certificates = 0

    @classmethod
    def count_mdp_check(cls, stopped_by_cap: bool) -> None:
        cls.mdp_checks += 1
        cls.mdp_checks_stopped_by_cap += stopped_by_cap

    @classmethod
    def count_certified_check(cls, valid: bool) -> None:
        cls.certified_checks += 1
        cls.invalid_certificates += not valid

    def __init__(self, synthesizer: paynt.synthesizer.synthesizer.Synthesizer):

        self.synthesizer = synthesizer
        self.colored_mdp = self.synthesizer.colored_mdp
        self.task = self.synthesizer.task

        self.iterations_dtmc: int | None = None
        self.acc_size_dtmc = 0
        self.avg_size_dtmc = 0

        self.iterations_mdp: int | None = None
        self.acc_size_mdp = 0
        self.avg_size_mdp = 0

        self.iterations_game: int | None = None
        self.acc_size_game = 0
        self.avg_size_game = 0

        self.synthesized_assignment: Any = None
        self.job_type: str | None = None
        # populated by finished_evaluation, read by get_summary_evaluation
        self.evaluations: list[Any] = []

        # MDP family (policy-tree synthesis): num_nodes/num_nodes_merged/num_leaves/num_leaves_merged/
        # postprocessing_time are set directly on a Statistic instance by
        # paynt.mdp_family.policy_tree_synthesizer.PolicyTreeSynthesizer.evaluate_all, not by this
        # constructor. Kept as Any rather than "int | None": the only reader (print_mdp_family_table_entries,
        # debug-only) always assumes these are already populated by the time it's called.
        self.num_mdps_total: Any = None
        self.num_mdps_sat: Any = None
        self.num_nodes: Any = None
        self.num_nodes_merged: Any = None
        self.num_leaves: Any = None
        self.num_leaves_merged: Any = None
        self.num_policies: Any = None
        self.num_policies_merged: Any = None
        self.postprocessing_time: Any = None

        self.parameter_space_size: int | None = None
        self.synthesis_timer = paynt.utils.timer.Timer()
        # a run that makes several searches (e.g. one per tree depth) prints the summary of its last one, set up to cover the whole run: the time of the
        # run, a line naming its searches, the counts of the earlier ones (see include), and lines that the run adds under the result
        self.run_time: float | None = None
        self.searches: str | None = None
        self.undecided_earlier = 0
        self.details: list[str] = []
        # set by such a run if its last search alone does not tell: why the run stopped before it finished, and the bounds known on its optimum
        self.stopped_by: str | None = None
        self.optimum_bounds: paynt.specification.bounds.Bounds | None = None
        self.status_horizon: float = Statistic.status_period_seconds
        self.mdp_checks_at_start = (Statistic.mdp_checks, Statistic.mdp_checks_stopped_by_cap)
        self.certified_checks_at_start = (Statistic.certified_checks, Statistic.invalid_certificates)

    def start(self, parameter_space: Any) -> None:
        logger.info(f"synthesis initiated, design space: {parameter_space.size_or_order}")
        self.parameter_space_size = parameter_space.size
        self.mdp_checks_at_start = (Statistic.mdp_checks, Statistic.mdp_checks_stopped_by_cap)
        self.certified_checks_at_start = (Statistic.certified_checks, Statistic.invalid_certificates)
        self.synthesis_timer.start()
        if not self.synthesis_timer_total.running:
            self.synthesis_timer_total.start()

    def iteration(self, model: Any) -> None:
        """Identify the type of the model and count corresponding iteration."""
        if isinstance(model, paynt.model.model.Mdp):
            model = model.model
        if stormpy.models.SparseDtmc.is_instantiation(model):
            self.iteration_dtmc(model.nr_states)
        elif stormpy.models.SparseMdp.is_instantiation(model):
            self.iteration_mdp(model.nr_states)
        else:
            logger.debug(f"unknown model type {type(model)}")

    def iteration_dtmc(self, size_dtmc: int) -> None:
        if self.iterations_dtmc is None:
            self.iterations_dtmc = 0
        self.iterations_dtmc += 1
        self.acc_size_dtmc += size_dtmc
        self.print_status()

    def iteration_mdp(self, size_mdp: int) -> None:
        if self.iterations_mdp is None:
            self.iterations_mdp = 0
        self.iterations_mdp += 1
        self.acc_size_mdp += size_mdp
        self.print_status()

    def iteration_game(self, size_game: int) -> None:
        if self.iterations_game is None:
            self.iterations_game = 0
        self.iterations_game += 1
        self.acc_size_game += size_game
        self.print_status()

    def new_fsc_found(self, value: Any, assignment: Any, size: int) -> None:
        round(self.synthesis_timer_total.read(), 1)
        # print(f'new opt: {value}')
        # print(f'new opt: {value}, elapsed {time_elapsed}s')
        # print(f'-----------PAYNT----------- \
        # \nValue = {value} | Time elapsed = {time_elapsed}s | FSC size = {size}\nFSC = {assignment}\n', flush=True)

    def status(self) -> str:
        ret_str = "> "
        assert self.synthesizer.explored is not None and self.parameter_space_size is not None
        fraction_explored = self.synthesizer.explored / self.parameter_space_size
        time_estimate = safe_division(self.synthesis_timer.read(), fraction_explored)
        percentage_explored = int(fraction_explored * 100000) / 1000.0
        ret_str += f"progress {percentage_explored}%"

        time_elapsed = int(self.synthesis_timer.read())
        ret_str += f", elapsed {time_elapsed} s"
        # a subnormal explored fraction (families of > 10^308 designs) overflows the division
        time_estimate = int(min(time_estimate, 1e308))
        ret_str += f", estimated {time_estimate} s"
        time_estimate_hours = math.floor(time_estimate / 3600)
        time_estimate_days = math.floor(time_estimate_hours / 24)
        time_estimate_years = math.floor(time_estimate_days / 365)
        if time_estimate_years > 0:
            s_ending = "s" if time_estimate_years > 1 else ""
            ret_str += f" ({time_estimate_years} year{s_ending})"
        elif time_estimate_days > 1:
            s_ending = "s" if time_estimate_days > 1 else ""
            ret_str += f" ({time_estimate_days} day{s_ending})"
        elif time_estimate_hours > 1:
            s_ending = "s" if time_estimate_hours > 1 else ""
            ret_str += f" ({time_estimate_hours} hour{s_ending})"

        iters: list[str] = []
        if self.iterations_game is not None:
            iters += [f"game: {self.iterations_game}"]
        if self.iterations_mdp is not None:
            iters += [f"MDP: {self.iterations_mdp}"]
        if self.iterations_dtmc is not None:
            iters += [f"DTMC: {self.iterations_dtmc}"]
        ret_str += ", iters = {" + ", ".join(iters) + "}"
        # ret_str += f", pres = {self.synthesizer.num_preserved}"

        spec = self.task.specification
        if spec.optimality is not None:
            opt = self.synthesizer.best_assignment_value
            if opt is None:
                opt = spec.optimality.optimum
            if opt is not None:
                if not isinstance(opt, stormpy.Rational):
                    opt = round(opt, 4)
                ret_str += f", opt = {opt}"
        return ret_str

    def print_status(self) -> None:
        if not self.synthesis_timer.read() > self.status_horizon:
            return
        logger.info(self.status())
        self.status_horizon = self.synthesis_timer.read() + Statistic.status_period_seconds

    def finished_synthesis(self) -> None:
        self.job_type = "synthesis"
        self.synthesis_timer.stop()
        self.synthesized_assignment = self.synthesizer.best_assignment

    def finished_evaluation(self, evaluations: list) -> None:
        self.job_type = "evaluation"
        self.synthesis_timer.stop()
        self.evaluations = evaluations

    def include(self, earlier: Statistic) -> None:
        """Add the counts of earlier, an earlier search of the same run, so that the summary of this search covers both."""
        if earlier.iterations_dtmc is not None:
            self.iterations_dtmc = (self.iterations_dtmc or 0) + earlier.iterations_dtmc
            self.acc_size_dtmc += earlier.acc_size_dtmc
        if earlier.iterations_mdp is not None:
            self.iterations_mdp = (self.iterations_mdp or 0) + earlier.iterations_mdp
            self.acc_size_mdp += earlier.acc_size_mdp
        if earlier.iterations_game is not None:
            self.iterations_game = (self.iterations_game or 0) + earlier.iterations_game
            self.acc_size_game += earlier.acc_size_game
        # the counters of the process: count from the start of the earlier search
        self.mdp_checks_at_start = earlier.mdp_checks_at_start
        self.certified_checks_at_start = earlier.certified_checks_at_start
        self.undecided_earlier += earlier.undecided_count()
        if self.synthesized_assignment is None:
            # the run has found one
            self.synthesized_assignment = earlier.synthesized_assignment

    def undecided_count(self) -> int:
        return self.undecided_earlier + sum(parameter_space.size for parameter_space in self.synthesizer.undecided)

    def search_line(self, label: str) -> str:
        """One line on this search, for a run that makes several and prints one summary at its end."""
        assert self.synthesizer.explored is not None and self.parameter_space_size is not None
        explored = int(self.synthesizer.explored / self.parameter_space_size * 100)
        result = self.get_summary_synthesis().split("\n")[0]
        size = self.colored_mdp.parameter_space.size_or_order
        return f"{label}: {result}, explored {explored} % of {size} designs in {round(self.synthesis_timer.time, 2)} s"

    def get_summary_specification(self) -> str:
        return specification_summary(self.task.specification)

    def get_summary_iterations(self) -> str:
        iterations = ""
        if self.iterations_game is not None:
            avg_size = round(safe_division(self.acc_size_game, self.iterations_game))
            type_stats = f"Game stats: avg game size: {avg_size}, iterations: {self.iterations_game}"
            iterations += f"{type_stats}\n"

        if self.iterations_mdp is not None:
            avg_size = round(safe_division(self.acc_size_mdp, self.iterations_mdp))
            type_stats = f"MDP stats: avg MDP size: {avg_size}, iterations: {self.iterations_mdp}"
            iterations += f"{type_stats}\n"

        if self.iterations_dtmc is not None:
            avg_size = round(safe_division(self.acc_size_dtmc, self.iterations_dtmc))
            type_stats = f"DTMC stats: avg DTMC size: {avg_size}, iterations: {self.iterations_dtmc}"
            iterations += f"{type_stats}\n"
        return iterations

    def get_summary_iteration_cap(self) -> str:
        checks = Statistic.mdp_checks - self.mdp_checks_at_start[0]
        stopped = Statistic.mdp_checks_stopped_by_cap - self.mdp_checks_at_start[1]
        if stopped == 0:
            return ""
        cap = paynt.specification.property.Property.max_minmax_iterations
        return f"MDP checks stopped at the iteration cap ({cap} iterations) before converging: {stopped} of {checks}\n"

    def get_summary_counts(self) -> str:
        return self.get_summary_iterations() + self.get_summary_iteration_cap() + self.get_summary_certificates()

    def get_summary_certificates(self) -> str:
        checks = Statistic.certified_checks - self.certified_checks_at_start[0]
        if checks == 0:
            return ""
        invalid = Statistic.invalid_certificates - self.certified_checks_at_start[1]
        return f"checks given a Storm certificate: {checks}, invalid certificates: {invalid}\n"

    @staticmethod
    def rounded(value: Any) -> Any:
        return value if isinstance(value, stormpy.Rational) else round(value, 6)

    def run_stopped_by(self) -> str | None:
        """Why the run stopped before it finished, None if it finished."""
        return self.stopped_by if self.stopped_by is not None else self.synthesizer.stopped_by

    def get_summary_synthesis(self) -> str:
        spec = self.task.specification
        undecided = self.undecided_count()
        undecided_line = f"\nundecided designs (sound model checking could not decide them): {undecided}" if undecided else ""
        stopped = self.run_stopped_by() is not None
        if spec.optimality is not None and spec.optimality.optimum is not None:
            result = f"optimum: {self.rounded(spec.optimality.optimum)}"
            if stopped:
                result += " (search stopped early, not proven optimal)"
        elif self.synthesized_assignment is not None:
            result = "feasible: yes"
        elif stopped:
            result = "feasible: unknown (search stopped early)"
        else:
            result = f"feasible: {'unknown' if undecided else 'no'}"
        bounds = self.optimum_bounds if self.optimum_bounds is not None else self.synthesizer.optimum_bounds()
        bounds_line = f"\nbounds: {self.interval(bounds)}" if bounds is not None else ""
        details = "".join(f"\n{line}" for line in self.details)
        return f"{result}{bounds_line}{undecided_line}{details}"

    @classmethod
    def interval(cls, bounds: paynt.specification.bounds.Bounds) -> str:
        lower = "-inf" if bounds.lower is None else cls.rounded(bounds.lower)
        upper = "inf" if bounds.upper is None else cls.rounded(bounds.upper)
        return f"[{lower}, {upper}]"

    def get_summary_evaluation(self) -> str:
        import paynt.synthesizer.synthesizer

        if not self.evaluations or not isinstance(self.evaluations[0], paynt.synthesizer.synthesizer.ParameterSpaceEvaluation):
            return ""
        members_sat = sum([evaluation.parameter_space.size for evaluation in self.evaluations if evaluation.sat])
        members_total = self.colored_mdp.parameter_space.size
        members_sat_percentage = int(round(members_sat / members_total * 100, 0))
        undecided = self.undecided_count()
        undecided_text = f", {undecided} undecided (sound model checking could not decide them)" if undecided else ""
        stopped_text = ", evaluation stopped early" if self.run_stopped_by() is not None else ""
        details = "".join(f"\n{line}" for line in self.details)
        return f"satisfied {members_sat}/{members_total} members ({members_sat_percentage}%){undecided_text}{stopped_text}{details}"

    def get_summary(self) -> str:
        assert self.synthesizer.explored is not None and self.parameter_space_size is not None
        fraction_explored = int((self.synthesizer.explored / self.parameter_space_size) * 100)
        time = self.synthesis_timer.time if self.run_time is None else self.run_time
        run = [f"method: {self.synthesizer.method_name}, synthesis time: {round(time, 2)} s"]
        if self.searches is not None:
            run.append(self.searches)
        underlying_mdp = self.colored_mdp.underlying_mdp
        run.append(
            f"number of holes: {self.colored_mdp.parameter_space.num_parameters}, "
            f"parameter space size: {self.colored_mdp.parameter_space.size_or_order}, "
            f"underlying MDP: {underlying_mdp.nr_states} states / {underlying_mdp.nr_choices} actions"
        )
        run.append(f"explored: {fraction_explored} %")
        run_section = "\n".join(run) + "\n" + self.get_summary_counts()

        if self.job_type == "synthesis":
            result = self.get_summary_synthesis()
        else:
            result = self.get_summary_evaluation()
        return summary_block([self.get_summary_specification(), run_section, result])

    def print(self) -> None:
        logger.info(f"\n{self.get_summary()}")

    def print_mdp_family_table_entries(self) -> None:
        model_info = "model info:\t"
        model_info += "\t".join(
            [
                "states",
                "choices",
                "MDPs",
                "states*MDPs",
                "SAT MDPs",
                "SAT %",
            ]
        )
        print(model_info)
        # print("\t\t",end="")
        print(self.colored_mdp.underlying_mdp.nr_states, end=" ")
        print(self.colored_mdp.underlying_mdp.nr_choices, end=" ")
        print(self.num_mdps_total, end=" ")
        print(self.colored_mdp.underlying_mdp.nr_states * self.num_mdps_total, end=" ")
        print(self.num_mdps_sat, end=" ")
        sat_by_total_percentage = round(self.num_mdps_sat / self.num_mdps_total * 100, 2)
        print(sat_by_total_percentage)

        headers = [
            "time",
            "nodes",
            "nodes (merged)",
            "leaves",
            "leaves (merged)",
            "leaves (merged) / MDPs %",
            "policies",
            "policies (merged)",
            "policies (merged) / SAT %",
            "pp time",
            "pp time %",
            "game iters",
            "MDP iters",
            "iters/MDPs %",
        ]
        synt_stats_header = "synthesis info:\t" + "\t".join(headers)
        print(synt_stats_header)

        # print("\t\t",end="")
        synthesis_time = int(self.synthesis_timer.time)
        print(synthesis_time, end=" ")
        print(self.num_nodes, end=" ")
        print(self.num_nodes_merged, end=" ")

        print(self.num_leaves, end=" ")
        print(self.num_leaves_merged, end=" ")
        leaves_by_mdps = round(self.num_leaves_merged / self.num_mdps_total * 100, 2)
        print(leaves_by_mdps, end=" ")

        print(self.num_policies, end=" ")
        print(self.num_policies_merged, end=" ")
        policies_by_sat = "N/A"
        if self.num_mdps_sat > 0:
            policies_by_sat = round(self.num_policies_merged / self.num_mdps_sat * 100, 2)
        print(policies_by_sat, end=" ")
        print(self.postprocessing_time, end=" ")
        postprocessing_time_percentage = round(self.postprocessing_time / synthesis_time * 100, 2)
        print(postprocessing_time_percentage, end=" ")

        print(self.iterations_game, end=" ")
        print(self.iterations_mdp, end=" ")
        iters_by_mdp = round((self.iterations_game + self.iterations_mdp) / self.num_mdps_total * 100, 2)  # type: ignore[operator]
        print(iters_by_mdp)
        print()
