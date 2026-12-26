"""Universally quantified parameters (paynt.synthesizer.forall): every engine on a game, on a family of MDPs and with --forall."""

import pytest

import paynt.mdp_family.robust
import paynt.parser.sketch
import paynt.specification.property
import paynt.synthesizer.forall
import paynt.synthesizer.synthesizer
import paynt.synthesizer.synthesizer_ar
import paynt.synthesizer.synthesizer_ar_robust
import paynt.utils.error_handling

from tests.helpers.models import load_colored_mdp, load_sketch

ENGINES = ["onebyone", "ar", "cegis", "hybrid", "smpmc"]


def run(colored_mdp, task, engine):
    return paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, engine).run()


@pytest.mark.parametrize("engine", ENGINES)
class TestGame:
    def test_the_opponent_plays_against_the_fsc(self, engine, posmg_test_game):
        # an opponent that cooperated would give 0.875
        result = run(posmg_test_game.colored_mdp, posmg_test_game.task, engine)
        assert result.value == pytest.approx(0.375, abs=1e-4)

    def test_memory_helps_against_the_opponent(self, engine, posmg_test_game):
        colored_mdp = posmg_test_game.factory.set_imperfect_memory_size(2)
        result = run(colored_mdp, posmg_test_game.task, engine)
        assert result.value == pytest.approx(0.439453, abs=1e-4)

    @pytest.mark.parametrize(("threshold", "feasible"), [(0.3, True), (0.4, False)])
    def test_a_constraint_holds_against_every_opponent(self, engine, threshold, feasible):
        colored_mdp, task = load_colored_mdp("tests/posmg-test-game", properties=f'<<0>> P>={threshold} [F "goal"]')
        assert run(colored_mdp, task, engine).success is feasible

    def test_the_result_leaves_the_opponent_open(self, engine, posmg_test_game):
        colored_mdp = posmg_test_game.colored_mdp
        result = run(colored_mdp, posmg_test_game.task, engine)
        for parameter in colored_mdp.forall_parameters:
            assert result.assignment.parameter_num_options(parameter) == colored_mdp.parameter_space.parameter_num_options(parameter)


@pytest.mark.parametrize("engine", ENGINES)
class TestFamily:
    @pytest.mark.parametrize(("props_name", "worst_case"), [("sketch.props", 0.45), ("min.props", 0.36)])
    def test_the_worst_case_over_the_environments(self, engine, props_name, worst_case):
        # the worst cases are worked out in the sketch
        colored_mdp, task = load_colored_mdp("tests/mdp-family-correlated", props_name=props_name)
        result = run(paynt.mdp_family.robust.robust_colored_mdp(colored_mdp), task, engine)
        assert result.value == pytest.approx(worst_case, abs=1e-4)


@pytest.mark.parametrize("engine", ENGINES)
class TestForallPattern:
    @pytest.mark.parametrize(("pattern", "feasible"), [("^x2$", True), ("^x1$", False)])
    def test_a_pattern_selects_the_environment(self, engine, pattern, feasible):
        # the answers SMPMC's robust tests check, see tests/synthesizer/smpmc/test_robust.py
        colored_mdp, task = load_colored_mdp("tests/smpmc-tiny")
        task.forall_pattern = pattern
        assert run(colored_mdp, task, engine).success is feasible


class TestForallChecker:
    def test_the_opponents_parameters_are_local(self, posmg_test_game):
        checker = paynt.synthesizer.forall.ForallChecker(posmg_test_game.colored_mdp, posmg_test_game.task)
        assert checker.local

    def test_the_environments_parameters_are_shared(self, mdp_family_rocks_4_2):
        colored_mdp = paynt.mdp_family.robust.robust_colored_mdp(mdp_family_rocks_4_2.colored_mdp)
        checker = paynt.synthesizer.forall.ForallChecker(colored_mdp, mdp_family_rocks_4_2.task)
        assert not checker.local

    def test_designs_leave_the_forall_parameters_open(self, posmg_test_game):
        colored_mdp = posmg_test_game.colored_mdp
        designs = list(paynt.synthesizer.forall.designs(colored_mdp, colored_mdp.parameter_space))
        assert len(designs) == paynt.synthesizer.forall.num_designs(colored_mdp, colored_mdp.parameter_space) == 4
        assert all(design.size == 2 for design in designs)

    def test_a_search_stopped_at_a_limit_decides_nothing(self, mdp_family_rocks_4_2, monkeypatch):
        colored_mdp = paynt.mdp_family.robust.robust_colored_mdp(mdp_family_rocks_4_2.colored_mdp)
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, mdp_family_rocks_4_2.task, "onebyone")
        original = paynt.synthesizer.synthesizer_ar.SynthesizerAR.synthesize

        def stopped(self, *args, **kwargs):
            # the search for a member that violates the specification stops before it finds one
            original(self, *args, **kwargs)
            self.stopped_by = "the time limit"
            return

        monkeypatch.setattr(paynt.synthesizer.synthesizer_ar.SynthesizerAR, "synthesize", stopped)
        result = synthesizer.run()
        assert not result.success
        assert result.stopped_by == "the time limit"


class TestForallOptions:
    def test_a_pattern_must_match(self):
        colored_mdp, task = load_colored_mdp("tests/smpmc-tiny")
        task.forall_pattern = "no_such_parameter"
        with pytest.raises(ValueError, match="matches no parameter"):
            paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "ar")

    def test_every_parameter_universally_quantified_verifies_the_family(self):
        # x1=1 fails for x2=3, see tests/synthesizer/smpmc/test_robust.py
        colored_mdp, task = load_colored_mdp("tests/smpmc-tiny")
        task.forall_pattern = "."
        assert not run(colored_mdp, task, "ar").success

    def test_a_game_has_its_opponent(self, posmg_test_game):
        posmg_test_game.task.forall_pattern = "P0"
        with pytest.raises(ValueError, match="POSMG"):
            paynt.synthesizer.synthesizer.Synthesizer.for_method(posmg_test_game.colored_mdp, posmg_test_game.task, "ar")

    def test_custom_constraints_are_refused(self):
        colored_mdp, task = load_colored_mdp("tests/smpmc-tiny")
        task.forall_pattern = "^x2$"
        task.constraint_name = "costs"
        with pytest.raises(NotImplementedError, match="--constraint costs"):
            paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "cegis")

    @pytest.mark.parametrize("engine", ["onebyone", "ar", "cegis", "hybrid"])
    def test_sound_mode_needs_smpmc(self, engine):
        factory, task = load_sketch("tests/smpmc-tiny", sound=True)
        task.forall_pattern = "^x2$"
        with pytest.raises(NotImplementedError, match="use --engine smpmc"):
            paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, engine)


MISSES_THE_TARGET = """dtmc

hole int P in {0..1};
hole int H in {0..1};

module m
    s : [0..3] init 0;
    [p0] s=0 & P=0 -> (s'=1);
    [p1] s=0 & P=1 -> (s'=2);
    [h0] s=1 & H=0 -> (s'=2);
    [h1] s=1 & H=1 -> (s'=3);
    [] s>=2 -> true;
endmodule

label "goal" = s=2;

rewards "cost"
    [p0] true : 5;
    [p1] true : 1;
endrewards
"""


@pytest.mark.parametrize("engine", ["onebyone", "ar", "smpmc"])
class TestAMemberThatMissesTheTarget:
    """P=0 costs 5 with H=0, but with H=1 it never reaches the goal: its reward is infinite there, so only P=1 (cost 1) works for every H."""

    @pytest.mark.parametrize(("prop", "success", "value"), [('R{"cost"}max=? [F "goal"]', True, 1), ('R{"cost"}>=2 [F "goal"]', False, None)])
    def test_its_infinite_reward_is_not_a_valid_value(self, tmp_path, engine, prop, success, value):
        sketch_path = tmp_path / "sketch.templ"
        sketch_path.write_text(MISSES_THE_TARGET)
        factory, task = paynt.parser.sketch.Sketch.load_sketch(str(sketch_path), "unused", properties=prop)
        task.forall_pattern = "^H$"
        result = run(factory.build(), task, engine)
        assert result.success is success
        if value is not None:
            assert result.value == pytest.approx(value)


class TestRobustAr:
    def test_a_family_gets_the_ar_that_checks_environments(self, mdp_family_rocks_4_2):
        colored_mdp = paynt.mdp_family.robust.robust_colored_mdp(mdp_family_rocks_4_2.colored_mdp)
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, mdp_family_rocks_4_2.task, "ar")
        assert type(synthesizer) is paynt.synthesizer.synthesizer_ar_robust.SynthesizerARRobust

    def test_a_game_keeps_its_bound(self, posmg_test_game):
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(posmg_test_game.colored_mdp, posmg_test_game.task, "ar")
        assert type(synthesizer) is paynt.synthesizer.synthesizer_ar.SynthesizerAR

    @pytest.mark.parametrize("search", ["best-first", "dfs"])
    @pytest.mark.parametrize(("props_name", "worst_case"), [("sketch.props", 0.45), ("min.props", 0.36)])
    def test_either_order_of_the_open_nodes_finds_the_worst_case(self, search, props_name, worst_case):
        colored_mdp, task = load_colored_mdp("tests/mdp-family-correlated", props_name=props_name)
        task.ar_settings = {"search": search}
        result = run(paynt.mdp_family.robust.robust_colored_mdp(colored_mdp), task, "ar")
        assert result.value == pytest.approx(worst_case, abs=1e-4)

    def test_a_search_setting_it_does_not_read_is_refused(self):
        colored_mdp, task = load_colored_mdp("tests/mdp-family-correlated")
        task.ar_settings = {"binary_split": False}
        with pytest.raises(paynt.utils.error_handling.InvalidInputError, match=r"--ar-binary-split does not apply to AR \(robust\)"):
            paynt.synthesizer.synthesizer.Synthesizer.for_method(paynt.mdp_family.robust.robust_colored_mdp(colored_mdp), task, "ar")

    def test_it_finds_the_robust_policy(self, mdp_family_rocks_4_2):
        colored_mdp = paynt.mdp_family.robust.robust_colored_mdp(mdp_family_rocks_4_2.colored_mdp)
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, mdp_family_rocks_4_2.task, "ar")
        assert synthesizer.run().success
        # the environments that made a candidate fail, the first one included
        assert len(synthesizer.environments) > 1


class TestPolicyIterationFallback:
    def test_a_check_stopped_at_the_iteration_cap_is_done_again(self, pomdp_maze):
        colored_mdp = pomdp_maze.colored_mdp
        mdp, _choices = colored_mdp.build(colored_mdp.parameter_space)
        prop = pomdp_maze.task.specification.optimality
        exact = mdp.model_check_property(prop).value
        min_max = paynt.specification.property.Property.environment.solver().min_max()
        cap = min_max.maximal_number_of_iterations
        min_max.maximal_number_of_iterations = 1
        try:
            capped = mdp.model_check_property(prop)
            again = paynt.synthesizer.forall.check_by_policy_iteration_if_capped(mdp, prop)
        finally:
            min_max.maximal_number_of_iterations = cap
        assert capped.bounds.stopped_by_cap and capped.value != pytest.approx(exact, rel=1e-3)
        assert again.value == pytest.approx(exact, rel=1e-3)
