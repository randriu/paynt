import pytest
import stormpy

import paynt.dt
import paynt.dt._utils
import paynt.dt.decision_tree
import paynt.parser.sketch
import paynt.synthesizer.statistic
import paynt.utils.timer

from tests.helpers.models import get_sketch_paths, load_sketch
from tests.helpers.reference import read_properties


class TestDtSynthesis:
    def test_synthesize_finds_the_known_optimum(self, dt_orchard):
        """At depth 0 a tree is a single leaf: the best one is `roll`."""
        synthesizer = paynt.dt.DtSynthesizer(dt_orchard.factory, dt_orchard.task)
        synthesizer.synthesize_tree(depth=0)
        assert synthesizer.best_tree is not None
        # SMPMC finds the same, see test_smpmc_inner_engine.py
        assert synthesizer.best_tree_value == pytest.approx(0.48450450140758644, abs=1e-6)
        assert synthesizer.best_tree.to_string() == "roll\n"


# the agent never sees the coin c: it decides only in phase 1
BLIND = """pomdp

observables
    phase
endobservables

module m
    phase : [0..2] init 0;
    c : [0..1] init 0;
    won : bool init false;
    [toss] phase=0 -> 0.5 : (phase'=1) & (c'=0) + 0.5 : (phase'=1) & (c'=1);
    [a] phase=1 -> (phase'=2) & (won'=c=0);
    [b] phase=1 -> (phase'=2) & (won'=c=1);
    [done] phase=2 -> true;
endmodule

label "goal" = won;
"""


class TestPomdpTrees:
    """Dt-pomdp, worked out in its sketch: a tree over the observable o needs depth 2 for the best memoryless policy, 2/3; seeing the secret wins always."""

    @pytest.mark.parametrize("method", ["ar", "smpmc"])
    @pytest.mark.parametrize(("depth", "optimum"), [(0, 1 / 2), (1, 7 / 12), (2, 2 / 3)])
    def test_the_best_tree_of_each_depth_has_the_value_by_hand(self, method, depth, optimum):
        factory, task = load_sketch("tests/dt-pomdp", task_kwargs={"tree_depth": 0})
        synthesizer = paynt.dt.DtSynthesizer(factory, task, method=method)
        synthesizer.synthesize_tree(depth)
        assert synthesizer.best_tree_value == pytest.approx(optimum, abs=1e-6)

    @pytest.mark.parametrize("method", ["ar", "smpmc"])
    def test_a_tree_with_no_variable_to_split_on_is_a_leaf(self, tmp_path, method):
        """BLIND: a guess wins with 1/2."""
        (tmp_path / "sketch.templ").write_text(BLIND)
        (tmp_path / "sketch.props").write_text('Pmax=? [F "goal"]\n')
        factory, task = paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"), task_kwargs={"tree_depth": 2})
        assert factory.variables == []
        synthesizer = paynt.dt.DtSynthesizer(factory, task, method=method)
        synthesizer.synthesize_tree(2)
        assert synthesizer.best_tree_value == pytest.approx(1 / 2)
        assert synthesizer.best_tree.get_depth() == 0


class TestTwoConstraints:
    """The trips of models/tests/time-energy as trees: with tree.props the two stages need different speeds."""

    def synthesize(self, depth):
        factory, task = load_sketch("tests/time-energy", sketch_name="tree.templ", props_name="tree.props")
        synthesizer = paynt.dt.DtSynthesizer(factory, task)
        synthesizer.synthesize_tree(depth)
        return synthesizer.best_tree

    def test_no_tree_of_depth_0_satisfies_both(self):
        assert self.synthesize(0) is None

    def test_a_tree_of_depth_1_drives_one_stage_fast(self):
        tree = self.synthesize(1)
        leaves = sorted(tree.action_labels[leaf.action] for leaf in tree.collect_terminals())
        assert leaves in (["fast", "medium"], ["__random__", "fast"])

    def test_the_least_energy_of_a_trip_of_4_hours_is_4(self):
        """optimality.props: at most 4 hours, the least energy, at depth 0."""
        factory, task = load_sketch("tests/time-energy", sketch_name="tree.templ", props_name="optimality.props")
        synthesizer = paynt.dt.DtSynthesizer(factory, task)
        synthesizer.synthesize_tree(0)
        assert synthesizer.best_tree_value == pytest.approx(4.0)


def tree_scheduler_value(tmp_path, project, depth, sketch_name="sketch.templ", props_name="sketch.props", **task_kwargs):
    """(the value of the tree, the value of the model with the tree's to_prism module added to the sketch, which synchronizes on the actions)."""
    factory, task = load_sketch(project, sketch_name=sketch_name, props_name=props_name, task_kwargs=task_kwargs)
    synthesizer = paynt.dt.DtSynthesizer(factory, task)
    synthesizer.synthesize_tree(depth)
    sketch_path, props_path = get_sketch_paths(project, sketch_name, props_name)
    with open(sketch_path) as file:
        (tmp_path / "scheduled.prism").write_text(file.read() + "\n" + synthesizer.best_tree.to_prism())
    program = stormpy.parse_prism_program(str(tmp_path / "scheduled.prism"), prism_compatibility=True)
    prop = stormpy.parse_properties(read_properties(props_path)[0], program)[0]
    model = stormpy.build_model(program, [prop])
    return synthesizer.best_tree_value, stormpy.model_checking(model, prop).get_value(model.initial_states[0])


class TestTreeEnumeration:
    """--tree-enumeration searches first the trees that extend the best tree of the smaller depth."""

    def test_every_design_is_searched_once(self, monkeypatch):
        explored = []
        monkeypatch.setattr(
            paynt.synthesizer.statistic.Statistic,
            "search_line",
            lambda stat, label: explored.append(stat.synthesizer.explored / stat.parameter_space_size) or "",
        )
        monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", paynt.utils.timer.Timer())
        factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2, "tree_enumeration": True})
        result = paynt.dt.DtSynthesizer(factory, task).run()
        assert explored == [1, 1, 1]
        assert result.value == pytest.approx(20.948148711838865, rel=1e-6)

    def test_the_rest_of_a_hint_keeps_the_bounds_ranges(self):
        factory, _ = load_sketch("tests/dt-maze")
        colored_mdp = factory.reset_tree(2)
        info = colored_mdp.feature_info
        space = colored_mdp.parameter_space
        decision, bound = info.decision_tree.root.parameters[0], info.decision_tree.root.parameters[1]
        bounds = space.parameter_options(bound)
        hint = space.copy()
        hint.parameter_set_options(decision, [0])
        hint.parameter_set_options(bound, [bounds[len(bounds) // 2]])
        spaces = paynt.dt._utils.hint_first(space, hint, info)
        assert spaces[0] is hint
        assert sum(s.size for s in spaces) == space.size
        for s in spaces:
            options = s.parameter_options(bound)
            start = bounds.index(options[0])
            assert options == bounds[start : start + len(options)]


class TestExportToPrism:
    def test_the_scheduler_of_a_tree_has_its_value(self, tmp_path):
        tree_value, scheduler_value = tree_scheduler_value(tmp_path, "tests/dt-maze", depth=2)
        assert scheduler_value == pytest.approx(tree_value, rel=1e-4)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason="the guards of the tree block place in the initial state, which the tree does not decide")
    def test_the_scheduler_leaves_the_actions_of_other_states_alone(self, tmp_path):
        tree_value, scheduler_value = tree_scheduler_value(tmp_path, "tests/dt-maze", depth=1)
        assert scheduler_value == pytest.approx(tree_value, rel=1e-4)

    def test_an_integer_with_the_values_0_and_1_stays_an_integer(self):
        """The trip of time-energy at depth 1: s takes the values 0 and 1 in the states a tree decides."""
        factory, task = load_sketch("tests/time-energy", sketch_name="tree.templ", props_name="tree.props", task_kwargs={"add_dont_care_action": False})
        synthesizer = paynt.dt.DtSynthesizer(factory, task)
        synthesizer.synthesize_tree(1)
        guards = sorted(line.split("]")[1].split("->")[0].strip() for line in synthesizer.best_tree.to_prism().splitlines() if line.strip().startswith("["))
        assert guards == ["s<=0", "s>0"]


@pytest.mark.parametrize(("domain", "is_bool"), [([False, True], True), ([0, 1], False), ([0, 1, 2], False)])
def test_only_a_boolean_of_the_model_is_a_boolean_variable(domain, is_bool):
    assert paynt.dt.decision_tree.DtVariable("v", domain).is_bool_var is is_bool


def test_a_scheduler_from_a_file_is_mapped_to_a_tree(tmp_path):
    """The optimal scheduler of dt-maze, written by Storm, given as --tree-map-scheduler: a tree of depth 3 makes its choices, so it has its value."""
    factory, task = load_sketch("tests/dt-maze")
    mdp = factory.build().underlying_mdp
    result = stormpy.model_checking(mdp, task.get_property().formula, extract_scheduler=True)
    (tmp_path / "scheduler.json").write_text(result.get_scheduler().to_json_str(mdp))
    factory, task = load_sketch("tests/dt-maze", task_kwargs={"scheduler_path": str(tmp_path / "scheduler.json"), "tree_depth": 3})
    mapped = paynt.dt.DtSynthesizer(factory, task).run()
    assert mapped.success
    assert mapped.value == pytest.approx(result.get_value(mdp.initial_states[0]))
