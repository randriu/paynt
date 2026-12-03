"""Integration tests of ColoredMdpTheory (Algorithm 1 "CheckMDPs") against a real colored MDP and real Storm model-checking calls, on the smpmc-tiny fixture
(see models/tests/smpmc-tiny)."""

from __future__ import annotations

import contextlib

import pytest

import paynt.parser.sketch
import paynt.specification.property
import paynt.synthesizer.smpmc
import paynt.synthesizer.smpmc.checker
import paynt.synthesizer.statistic

from tests.helpers.models import load_sketch


class TestColoredMdpTheoryOnFullAssignments:
    """For a *complete* assignment (every parameter fixed), check()'s verdict has an unambiguous ground truth: build the concrete DTMC directly and compare."""

    def test_every_full_assignment_agrees_with_direct_model_checking(self, smpmc_tiny):
        prop = smpmc_tiny.task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)

        parameter_space = smpmc_tiny.colored_mdp.parameter_space
        checked_at_least_one_sat = False
        checked_at_least_one_unsat = False
        for combination in parameter_space.all_combinations():
            fixed = dict(enumerate(combination))
            assignment = parameter_space.construct_assignment(combination)
            dtmc = smpmc_tiny.colored_mdp.build_assignment(assignment)
            real_sat = dtmc.model_check_property(prop).sat
            checked_at_least_one_sat |= real_sat
            checked_at_least_one_unsat |= not real_sat

            # viable(fixed) should hold iff real_sat -- so asking for polarity=True must be inconclusive
            # (not refuted) when real_sat is True, and refuted when real_sat is False
            viable_result = theory.check(fixed, True)
            assert (viable_result is None) == real_sat, f"{fixed}: real_sat={real_sat}, viable check={viable_result}"

            # dually for the not-viable literal
            not_viable_result = theory.check(fixed, False)
            assert (not_viable_result is None) == (not real_sat), f"{fixed}: real_sat={real_sat}, not-viable check={not_viable_result}"

        # a meaningful test needs the fixture to actually contain both outcomes
        assert checked_at_least_one_sat
        assert checked_at_least_one_unsat


class TestColoredMdpTheorySingletonEta:
    """For a fully fixed (singleton) eta, check() computes the value on build_assignment()'s DTMC and not on the MDP-typed model that ColoredMdp.build()
    returns, whose minmax solve can differ from the exact value by slightly more than model_checking_precision: enough to make SynthesizerSMPMC's optimality
    loop treat a non-improving witness as still viable."""

    def test_a_full_assignment_is_checked_via_the_exact_dtmc_value_not_build(self):
        factory, task = load_sketch("tests/generic-maze")
        colored_mdp = factory.build()
        prop = task.specification.optimality
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, prop)

        assignment = colored_mdp.parameter_space.pick_any()
        expected = colored_mdp.build_assignment(assignment).model_check_property(prop, alt=False).value

        fixed = {p: assignment.parameter_options(p)[0] for p in range(assignment.num_parameters)}
        # a threshold exactly at the expected value: computed via build() (MDP-typed, minmax-solved) instead of build_assignment() (DTMC-typed, exact), the
        # value could differ by an amount straddling model_checking_precision, and this refutation would come back inconclusive (None)
        prop.update_optimum(expected)
        result = theory.check(fixed, polarity=True)

        assert result is not None, (
            "expected this witness to be refuted (its value cannot strictly improve on itself), "
            "but check() returned inconclusive -- the singleton-eta shortcut may have regressed"
        )


class TestColoredMdpTheoryOutOfRangeValues:
    """An out-of-range option is inconclusive (the plain in_range() constraint rejects it) and is not passed on to ColoredMdp.build(), whose submodel
    construction would fail with a deadlock-state error.

    See the guard in checker.py's check().
    """

    def test_out_of_range_option_is_inconclusive_not_a_crash(self, smpmc_tiny):
        prop = smpmc_tiny.task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)
        # parameter 0 (x1) only has options [0,1,2,3] -- 9999 is never valid
        assert theory.check({0: 9999}, True) is None
        assert theory.check({0: 9999}, False) is None


class TestColoredMdpTheoryRelevantParameters:
    """relevant_parameters(eta, sub_mdp): the parameters in the colors of the choices of the states of the sub-MDP C[eta]."""

    @staticmethod
    def parameters_in_colors(colored_mdp, sub_mdp):
        pairs = colored_mdp.coloring.getChoiceToAssignment()
        row_groups = colored_mdp.underlying_mdp.nondeterministic_choice_indices
        union = set()
        for state in sub_mdp.underlying_mdp_state_map:
            for choice in range(row_groups[state], row_groups[state + 1]):
                union.update(parameter for parameter, _option in pairs[choice])
        return union

    @pytest.mark.parametrize("project", ["tests/smpmc-tiny", "tests/generic-maze", "tests/mdp-family-avoid-8-2-easy"])
    def test_is_the_parameters_in_the_colors_of_the_sub_mdp(self, project):
        factory, task = load_sketch(project)
        colored_mdp = factory.build()
        specification = task.specification
        prop = specification.optimality if specification.optimality is not None else specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, prop)
        space = colored_mdp.parameter_space

        step = max(1, space.num_parameters // 6)
        for num_fixed in range(0, space.num_parameters, step):
            eta = space.copy()
            for parameter in range(num_fixed):
                eta.parameter_set_options(parameter, [space.parameter_options(parameter)[0]])
            sub_mdp, _choices = colored_mdp.build(eta)
            relevant = theory.relevant_parameters(eta, sub_mdp)
            assert isinstance(relevant, set)
            assert relevant == self.parameters_in_colors(colored_mdp, sub_mdp), f"{num_fixed} parameters fixed"

    def test_the_sub_mdp_of_a_smaller_space_depends_on_no_more_parameters(self, smpmc_tiny):
        prop = smpmc_tiny.task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)
        space = smpmc_tiny.colored_mdp.parameter_space
        eta = space.copy()
        sub_mdp, _choices = smpmc_tiny.colored_mdp.build(eta)
        whole = theory.relevant_parameters(eta, sub_mdp)
        assert whole <= set(range(space.num_parameters))
        eta.parameter_set_options(0, [space.parameter_options(0)[0]])
        sub_mdp, _choices = smpmc_tiny.colored_mdp.build(eta)
        assert theory.relevant_parameters(eta, sub_mdp) <= whole


NEVER_DONE = """dtmc

hole int H in {0,1};

module m
    s : [0..2] init 0;
    [] s=0 & H=0 -> (s'=1);
    [] s=0 & H=1 -> 0.5 : (s'=1) + 0.5 : (s'=0);
    [] s>=1 -> true;
endmodule

label "done" = s=2;

rewards "cost"
    s=0 : 1;
endrewards
"""

# value iteration needs many steps for either design: done with probability 0.5 or 0.7
RETRY_LOOP = """dtmc

hole int H in {0,1};

module m
    s : [0..2] init 0;
    [] s=0 & H=0 -> 0.9 : (s'=0) + 0.05 : (s'=1) + 0.05 : (s'=2);
    [] s=0 & H=1 -> 0.9 : (s'=0) + 0.07 : (s'=1) + 0.03 : (s'=2);
    [] s>=1 -> true;
endmodule

label "done" = s=1;
"""


def retry_loop_theory(tmp_path, props, forall_parameters=None):
    (tmp_path / "sketch.templ").write_text(RETRY_LOOP)
    (tmp_path / "sketch.props").write_text(props)
    factory, task = paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"))
    colored_mdp = factory.build()
    theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, task.specification.constraints[0], forall_parameters=forall_parameters)
    sub_mdp, _selected_choices = colored_mdp.build(colored_mdp.parameter_space)
    return theory, sub_mdp


@contextlib.contextmanager
def iteration_cap(cap):
    min_max = paynt.specification.property.Property.environment.solver().min_max()
    previous = min_max.maximal_number_of_iterations
    min_max.maximal_number_of_iterations = cap
    try:
        yield
    finally:
        min_max.maximal_number_of_iterations = previous


class TestColoredMdpTheoryIterationCap:
    """_model_check lets policy iteration decide a check that value iteration stops at the iteration cap, if its value would refute and its lower bound does not
    show the refutation.

    On models/tests/generic-maze, value iteration for R{"steps"}max=?[F "goal"] (~903.9 million) stops at the cap far below the value. On RETRY_LOOP, the
    probability of done is 0.5 or 0.7, and value iteration needs about 100 iterations.
    """

    @staticmethod
    def maze_theory_and_sub_mdp():
        factory, task = load_sketch("tests/generic-maze")
        colored_mdp = factory.build()
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, task.specification.optimality)
        sub_mdp, _selected_choices = colored_mdp.build(colored_mdp.parameter_space)
        return theory, sub_mdp

    def test_a_capped_worst_case_that_would_refute_is_decided_by_policy_iteration(self):
        """The capped worst case is below 1 million, the true one is not."""
        theory, sub_mdp = self.maze_theory_and_sub_mdp()
        theory.prop.update_optimum(1e6)
        stopped = paynt.synthesizer.statistic.Statistic.mdp_checks_stopped_by_cap

        result = theory._model_check(sub_mdp, polarity=False, several_designs=True)

        assert theory.policy_iteration_checks == 1
        assert result.value == pytest.approx(903940953.7112827, rel=1e-6)
        assert not theory._refutes(result, polarity=False, several_designs=True)
        assert paynt.synthesizer.statistic.Statistic.mdp_checks_stopped_by_cap == stopped + 1

    def test_a_capped_worst_case_that_refutes_nothing_stays(self):
        theory, sub_mdp = self.maze_theory_and_sub_mdp()
        theory.prop.update_optimum(1000)

        result = theory._model_check(sub_mdp, polarity=False, several_designs=True)

        assert result.bounds.stopped_by_cap and result.sat is False
        assert theory.policy_iteration_checks == 0

    def test_a_converged_best_case_stays(self):
        theory, sub_mdp = self.maze_theory_and_sub_mdp()

        result = theory._model_check(sub_mdp, polarity=True, several_designs=True)

        assert theory.policy_iteration_checks == 0
        assert result.value == pytest.approx(6.889152753447105, rel=1e-4)

    def test_an_infinite_value_stays(self, tmp_path):
        """No design reaches done: graph analysis gives the infinite least cost."""
        (tmp_path / "sketch.templ").write_text(NEVER_DONE)
        (tmp_path / "sketch.props").write_text('R{"cost"}min=? [F "done"]\n')
        factory, task = paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"))
        colored_mdp = factory.build()
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, task.specification.optimality)
        sub_mdp, _selected_choices = colored_mdp.build(colored_mdp.parameter_space)

        assert theory._model_check(sub_mdp, polarity=True, several_designs=True).value == float("inf")
        assert theory.policy_iteration_checks == 0

    def test_a_capped_best_case_does_not_refute_wrongly(self, tmp_path):
        """After 1 iteration the best case is 0.095, the design with 0.7 satisfies P>=0.6."""
        theory, sub_mdp = retry_loop_theory(tmp_path, 'P>=0.6 [F "done"]\n')

        with iteration_cap(1):
            assert theory.check({}, True) is None

        assert theory.policy_iteration_checks == 1

    def test_a_refutation_the_lower_bound_shows_stays(self, tmp_path):
        """After 10 iterations the worst case is above 0.3 already."""
        theory, sub_mdp = retry_loop_theory(tmp_path, 'P>=0.3 [F "done"]\n')

        with iteration_cap(10):
            result = theory._model_check(sub_mdp, polarity=False, several_designs=True)

        assert result.bounds.stopped_by_cap and result.bounds.lower >= 0.3
        assert theory.policy_iteration_checks == 0

    def test_a_refutation_the_lower_bound_does_not_show_is_decided_by_policy_iteration(self, tmp_path):
        """After 10 iterations the worst case is 0.343, its lower bound 0.326."""
        theory, sub_mdp = retry_loop_theory(tmp_path, 'P>=0.34 [F "done"]\n')

        with iteration_cap(10):
            result = theory._model_check(sub_mdp, polarity=False, several_designs=True)

        assert theory.policy_iteration_checks == 1
        assert result.value == pytest.approx(0.5, abs=1e-4)

    def test_a_robust_search_takes_no_capped_value_as_a_bound(self, tmp_path):
        theory, sub_mdp = retry_loop_theory(tmp_path, 'P>=0.3 [F "done"]\n', forall_parameters=[0])

        with iteration_cap(10):
            result = theory._model_check(sub_mdp, polarity=False, several_designs=True)

        assert theory.policy_iteration_checks == 1
        assert result.value == pytest.approx(0.5, abs=1e-4)


class TestColoredMdpTheoryCache:
    def test_repeated_query_is_served_from_cache_without_a_second_model_check(self, smpmc_tiny):
        prop = smpmc_tiny.task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)
        fixed = {0: 0, 1: 0, 2: 0}
        theory.check(fixed, True)
        calls_after_first = theory.mc_calls
        theory.check(fixed, True)
        assert theory.mc_calls == calls_after_first, "a repeated query should hit the cache, not call Storm again"

    def test_inconclusive_cache_entry_is_not_reused_across_an_epoch_change(self, smpmc_tiny, smpmc_tiny_optimality):
        prop = smpmc_tiny_optimality.task.specification.optimality
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)
        fixed = {0: 0, 1: 0, 2: 0}
        assert theory.check(fixed, True) is None  # inconclusive
        calls_after_first = theory.mc_calls
        theory.epoch += 1
        theory.check(fixed, True)
        assert theory.mc_calls == calls_after_first + 1, "an inconclusive verdict from a stale epoch must not be reused"


class TestColoredMdpTheoryStatisticWiring:
    """The theory's check() can be given the run's Statistic object, which feeds the iteration counting and the throttled status line that AR and CEGIS use too
    (see Statistic.iteration/.status in paynt/synthesizer/statistic.py)."""

    def _theory_with_real_stat(self, colored_mdp, task):
        synthesizer = paynt.synthesizer.smpmc.SynthesizerSMPMC(colored_mdp, task)
        synthesizer.stat = paynt.synthesizer.statistic.Statistic(synthesizer)
        synthesizer.explored = 0
        prop = task.specification.optimality if task.specification.has_optimality else task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, prop, synthesizer.stat)
        return synthesizer, theory

    def test_stat_is_optional(self, smpmc_tiny):
        """ColoredMdpTheory works without a stat argument, the default."""
        prop = smpmc_tiny.task.specification.constraints[0]
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(smpmc_tiny.colored_mdp, prop)
        assert theory.stat is None
        # a full round of checks over every combination must not raise just because stat is absent
        for combination in smpmc_tiny.colored_mdp.parameter_space.all_combinations():
            theory.check(dict(enumerate(combination)), True)

    def test_a_model_check_is_recorded_as_a_dtmc_iteration(self, smpmc_tiny):
        synthesizer, theory = self._theory_with_real_stat(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        assert synthesizer.stat.iterations_dtmc is None
        theory.check({0: 0, 1: 0, 2: 0}, True)  # a full assignment -> the singleton-eta/DTMC path
        assert synthesizer.stat.iterations_dtmc == 1
        assert synthesizer.stat.iterations_mdp is None

    def test_a_cache_hit_does_not_double_count_an_iteration(self, smpmc_tiny):
        synthesizer, theory = self._theory_with_real_stat(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        fixed = {0: 0, 1: 0, 2: 0}
        theory.check(fixed, True)
        theory.check(fixed, True)
        assert synthesizer.stat.iterations_dtmc == 1

    def test_a_fresh_refutation_increments_explored_on_the_synthesizer(self, smpmc_tiny):
        synthesizer, theory = self._theory_with_real_stat(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        assert synthesizer.explored == 0
        # {x1=1, x2=3} (option indices 0 and 0) is enough to refute viable for this sketch: P>=0.1[F "done"] fails for it (see the ground-truth sweep above)
        result = theory.check({0: 0, 1: 0}, True)
        assert result is not None, "expected a refutation to set up this test meaningfully"
        assert synthesizer.explored > 0

    def test_a_cache_hit_does_not_double_count_explored(self, smpmc_tiny):
        synthesizer, theory = self._theory_with_real_stat(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        fixed = {0: 0, 1: 0}
        theory.check(fixed, True)
        explored_after_first = synthesizer.explored
        assert explored_after_first > 0
        theory.check(fixed, True)
        assert synthesizer.explored == explored_after_first


class TestWorstCaseBounds:
    """A robust search on smpmc-tiny with x2 universally quantified: the policy x1=4, x3=8 (options 3 and 0) reaches "done" for both values of x2, so its worst
    case is 1.0."""

    policy = {0: 3, 2: 0}

    def _theory(self, colored_mdp, task):
        return paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, task.specification.constraints[0], forall_parameters=[1])

    def test_a_refuted_not_viable_literal_bounds_its_policy(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        assert theory.check(self.policy, False) is not None
        bound = theory.worst_case_bound(self.policy)
        assert bound is not None and bound.value == pytest.approx(1.0) and not bound.exact

    def test_a_refuted_full_assignment_makes_the_bound_exact(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.check({**self.policy, 1: 0}, False)
        bound = theory.worst_case_bound(self.policy)
        assert bound is not None and bound.exact

    def test_a_cached_refutation_bounds_its_policy_too(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.check(self.policy, False)
        theory._worst_case.clear()
        calls = theory.mc_calls
        theory.check({**self.policy, 1: 1}, False)
        assert theory.mc_calls == calls, "the query should have been answered by the cached refutation"
        assert theory.worst_case_bound(self.policy) is not None

    def test_a_viable_literal_does_not_bound_the_worst_case(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.check({0: 0, 1: 0, 2: 0}, True)
        assert theory.worst_case_bound({0: 0, 2: 0}) is None

    def test_a_cached_refutation_of_unknown_value_leaves_the_policy_unbounded(self, smpmc_tiny):
        """The environments of a policy are covered by refutations, and the worst of their values bounds the policy's worst case: one without a value (so, no
        bound on its region) means no bound at all for the policy."""
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.cache.insert_refuted({**self.policy, 1: 1}, False, [0, 1, 2], theory.epoch)
        calls = theory.mc_calls
        assert theory.check({**self.policy, 1: 1}, False) is not None
        assert theory.mc_calls == calls, "the query should have been answered by the cached refutation"
        assert theory.worst_case_bound(self.policy) is None

    def test_a_refutation_with_a_value_bounds_the_query_even_next_to_one_without(self, smpmc_tiny):
        """The refutation of x2 == 0 does not depend on x2 (the policy never reaches the state that reads it), so it refutes x2 == 1 as well, with its value."""
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        assert theory.check({**self.policy, 1: 0}, False) is not None
        theory.cache.insert_refuted({**self.policy, 1: 1}, False, [0, 1, 2], theory.epoch)
        assert theory.check({**self.policy, 1: 1}, False) is not None
        bound = theory.worst_case_bound(self.policy)
        assert bound is not None and bound.value == pytest.approx(1.0)

    def test_a_policy_without_a_bound_is_not_bounded_by_later_refutations_either(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.cache.insert_refuted({**self.policy, 1: 1}, False, [0, 1, 2], theory.epoch)
        theory.check({**self.policy, 1: 1}, False)
        theory.check({**self.policy, 1: 0}, False)
        assert theory.worst_case_bound(self.policy) is None

    def test_the_unknown_is_dropped_with_the_epoch_too(self, smpmc_tiny):
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.cache.insert_refuted({**self.policy, 1: 1}, False, [0, 1, 2], theory.epoch)
        theory.check({**self.policy, 1: 1}, False)
        theory.epoch += 1
        theory.check({**self.policy, 1: 0}, False)
        bound = theory.worst_case_bound(self.policy)
        assert bound is not None and bound.value == pytest.approx(1.0)

    def test_bounds_are_dropped_with_the_epoch(self, smpmc_tiny):
        """They cover the environments only under the threshold they were refuted against."""
        theory = self._theory(smpmc_tiny.colored_mdp, smpmc_tiny.task)
        theory.check(self.policy, False)
        theory.epoch += 1
        assert theory.worst_case_bound(self.policy) is None
