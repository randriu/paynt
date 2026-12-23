"""The search orders of AR (see paynt.synthesizer.search_node)."""

from __future__ import annotations

import itertools
import math
import weakref
from types import SimpleNamespace

import pytest

import paynt.model.model
import paynt.parameter_space.parameter_space
import paynt.parser.sketch
import paynt.specification.property_result
import paynt.synthesizer.search_node as search_node
import paynt.synthesizer.synthesizer
import paynt.synthesizer.synthesizer_ar
import paynt.utils.timer

from tests.helpers.engines import PLAIN, search
from tests.helpers.models import get_sketch_paths, load_colored_mdp

# best-first searches by an estimate, with eager evaluation or binary splits (see SynthesizerAR), each on top of plain AR; "default" is AR's defaults
SEARCHES = {
    name: PLAIN | settings
    for name, settings in {
        "estimate": {"search": "best-first", "plunge": 1.0, "best_first_key": "estimate"},
        "eager": {"search": "best-first", "eager_evaluation": True},
        "eager plunge": {"search": "best-first", "plunge": 1.0, "eager_evaluation": True},
        "eager estimate": {"search": "best-first", "eager_evaluation": True, "best_first_key": "estimate", "lazy_pruning": True, "harmonization": True},
        "binary": {"search": "best-first", "plunge": 1.0, "binary_split": "one-vs-rest"},
        "eager binary": {"search": "best-first", "plunge": 1.0, "eager_evaluation": True, "binary_split": "one-vs-rest", "harmonization": True},
        "eager unused-with-heaviest": {"search": "best-first", "plunge": 1.0, "eager_evaluation": True, "binary_split": "unused-with-heaviest"},
        "eager balanced": {"search": "best-first", "eager_evaluation": True, "binary_split": "balanced", "lazy_pruning": True},
        "learned": {"search": "best-first", "plunge": 1.0, "eager_evaluation": True, "learned_splitter": True, "harmonization": True},
    }.items()
} | {"default": {}}
OBJECTIVES = [("tests/generic-maze", "sketch.props"), ("tests/time-energy", "optimality.props"), ("tests/pomdp-maze", "sketch.props")]


class Node(SimpleNamespace):
    # a class of its own, which takes weak references
    pass


def node(name, promise):
    return Node(name=name, promise=promise, parent_info=None, park=lambda: None, unpark=lambda: None, drop_hint=lambda: None)


def pop_all(frontier):
    names = []
    while frontier:
        names.append(frontier.pop().name)
    return names


def test_depth_first_takes_the_last_pushed():
    frontier = search_node.DepthFirst()
    frontier.push([node("a", 0), node("b", 0)])
    frontier.push([node("c", 0)])
    assert pop_all(frontier) == ["c", "b", "a"]
    assert frontier.max_size == 3


class TestBestFirst:
    def test_takes_the_most_promising_first(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: 0.0)
        frontier.push([node("a", 1), node("b", 3), node("c", 2)])
        assert pop_all(frontier) == ["b", "c", "a"]

    def test_takes_the_last_pushed_among_equals(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: 0.0)
        frontier.push([node("a", 1), node("b", 1)])
        assert pop_all(frontier) == ["b", "a"]

    def test_plunges_into_a_child_nearly_as_promising(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: 0.5)
        frontier.push([node("old", 10)])
        frontier.push([node("child", 9.6)])
        assert frontier.pop().name == "child"
        assert frontier.pop().name == "old"

    def test_jumps_to_the_best_node_from_a_child_much_less_promising(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: 0.5)
        frontier.push([node("old", 10)])
        frontier.push([node("child", 9)])
        assert pop_all(frontier) == ["old", "child"]

    def test_unknown_promise_first(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: math.inf)
        frontier.push([node("known", 5), node("unknown", math.inf)])
        assert frontier.pop().name == "unknown"

    def test_always_plunges_with_too_many_open_nodes(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: 0.0, max_open=2)
        frontier.push([node("a", 10), node("b", 9)])
        frontier.push([node("child", 1)])
        assert frontier.pop().name == "child"

    def test_open_nodes_leave_out_the_explored_ones(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: math.inf)
        frontier.push([node("old", 10)])
        frontier.push([node("a", 1), node("b", 2)])
        assert frontier.pop().name == "b"
        assert sorted(n.name for n in frontier.open_nodes()) == ["a", "old"]
        assert len(frontier) == 2

    def test_keeps_no_node_taken_while_plunging(self):
        frontier = search_node.BestFirst(lambda n: n.promise, lambda best: math.inf)
        frontier.push([node("old", 10)])
        frontier.push([node("child", 1)])
        child = weakref.ref(frontier.pop())
        assert child() is None
        assert frontier.pop().name == "old"


def test_a_parked_node_gets_its_space_back():
    space = paynt.parameter_space.parameter_space.ParameterSpace()
    space.add_parameter("x", [0, 1, 2])
    space.add_parameter("y", [0, 1])
    root = search_node.SearchNode(space)
    root.analysis_result = SimpleNamespace(constraints_result=None, optimality_result=None)
    child = root.split(0, [[0], [1, 2]])[1]
    child.analysis_result = root.analysis_result
    grandchild = child.split(1, [[0], [1]])[0]
    grandchild.park()
    grandchild.unpark()
    assert [grandchild.parameter_space.parameter_options(p) for p in range(2)] == [[1, 2], [0]]


def test_a_parked_node_gets_the_narrowest_options_of_a_parameter_split_twice():
    space = paynt.parameter_space.parameter_space.ParameterSpace()
    space.add_parameter("x", [0, 1, 2])
    root = search_node.SearchNode(space)
    root.analysis_result = SimpleNamespace(constraints_result=None, optimality_result=None)
    child = root.split(0, [[0], [1, 2]])[1]
    child.analysis_result = root.analysis_result
    grandchild = child.split(0, [[1], [2]])[1]
    grandchild.park()
    grandchild.unpark()
    assert grandchild.parameter_space.parameter_options(0) == [2]


def test_a_node_leaving_the_dive_drops_the_hint_of_its_children():
    space = paynt.parameter_space.parameter_space.ParameterSpace()
    space.add_parameter("x", [0, 1])
    root = search_node.SearchNode(space)
    root.analysis_result = SimpleNamespace(constraints_result=None, optimality_result=None)
    root.selected_choices = "hint"
    root.children = root.split(0, [[0], [1]])
    root.drop_hint()
    assert root.children[0].parent_info.selected_choices is None


def run(project, settings, props_name="sketch.props"):
    colored_mdp, task = load_colored_mdp(project, props_name=props_name)
    with search(settings):
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "ar")
        return synthesizer, synthesizer.run()


@pytest.mark.parametrize("settings", SEARCHES.values(), ids=SEARCHES.keys())
@pytest.mark.parametrize("project, props_name", OBJECTIVES)
def test_finds_the_optimum_of_the_depth_first_search(settings, project, props_name):
    _, expected = run(project, PLAIN, props_name)
    _, result = run(project, settings, props_name)
    assert result.value == pytest.approx(expected.value, rel=1e-3)


# options 0-5, the scheduler uses 1-4
WEIGHTS = {1: (0.4, 1), 2: (0.3, 1), 3: (0.2, 1), 4: (0.1, 1)}
BINARY_SPLITS = {
    "one-vs-rest": [[0, 2, 3, 4, 5], [1]],
    "unused-with-heaviest": [[2, 3, 4], [0, 1, 5]],
    "balanced": [[2, 3], [0, 1, 4, 5]],
}


@pytest.mark.parametrize("mode, expected", BINARY_SPLITS.items())
def test_a_binary_split(mode, expected):
    assert paynt.synthesizer.synthesizer_ar.binary_suboptions(list(range(6)), [1, 2, 3, 4], WEIGHTS, mode) == expected


@pytest.mark.parametrize("mode", BINARY_SPLITS)
@pytest.mark.parametrize("used, weights", [([3, 1], {}), ([0, 1, 2, 3, 4, 5], {}), ([4, 2, 1], WEIGHTS), ([1, 2, 3, 4], WEIGHTS)])
def test_both_children_of_a_binary_split_leave_out_a_used_option(mode, used, weights):
    rest, first = paynt.synthesizer.synthesizer_ar.binary_suboptions(list(range(6)), used, weights, mode)
    assert sorted(rest + first) == list(range(6))
    assert not set(used) <= set(rest) and not set(used) <= set(first)


def test_a_binary_search_splits_into_two():
    synthesizer, _ = run("tests/pomdp-maze", SEARCHES["eager binary"])
    assert synthesizer.search_counters["split children"] == 2 * synthesizer.search_counters["splits"] > 0


def synthesizer_of(project):
    colored_mdp, task = load_colored_mdp(project)
    return paynt.synthesizer.synthesizer_ar.SynthesizerAR(colored_mdp, task)


def test_a_learned_score_factor_compares_a_parameter_with_all():
    synthesizer = synthesizer_of("tests/generic-maze")
    synthesizer.split_drops = {0: (3.0, 1.0, 3), 1: (8.0, 2.0, 4), None: (11.0, 3.0, 7)}
    # 3 samples are not enough
    assert synthesizer.split_score_factor(0) == 1.0
    assert synthesizer.split_score_factor(1) == pytest.approx((8.0 / 2.0) / (11.0 / 3.0))
    assert synthesizer.split_score_factor(2) == 1.0


def test_the_learned_splitter_ignores_an_infinite_best_case():
    synthesizer = synthesizer_of("tests/generic-maze")
    optimality = synthesizer.task.specification.optimality
    result = paynt.specification.property_result.MdpOptimalityResult(optimality, primary=SimpleNamespace(optimistic_value=math.inf))
    node = SimpleNamespace(
        split_prediction=(0, 1.0), parent_info=SimpleNamespace(objective_bound=5.0), analysis_result=SimpleNamespace(optimality_result=result)
    )
    synthesizer.learn_split(node)
    assert synthesizer.split_drops == {}


def test_the_learned_splitter_learns_from_the_splits():
    synthesizer, _ = run("tests/generic-maze", SEARCHES["learned"])
    assert synthesizer.search_counters["split drop samples"] > 0


def test_the_only_constraint_without_an_objective_is_not_checked_in_the_worst_case(tmp_path, monkeypatch):
    props_path = tmp_path / "constraint.props"
    # the optimum is 8.13, so no design satisfies it
    props_path.write_text('R{"steps"}<=8.1 [F "goal"]\n')
    factory, task = paynt.parser.sketch.Sketch.load_sketch(get_sketch_paths("tests/generic-maze")[0], str(props_path))
    directions = []
    model_check_property = paynt.model.model.Mdp.model_check_property

    def check(self, prop, alt=False):
        if self.model.is_nondeterministic_model:
            directions.append(alt)
        return model_check_property(self, prop, alt)

    monkeypatch.setattr(paynt.model.model.Mdp, "model_check_property", check)
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "ar").run()
    assert not result.success
    assert len(directions) > 1 and not any(directions)


def test_the_estimate_learns_from_the_splits():
    synthesizer, _ = run("tests/generic-maze", SEARCHES["estimate"])
    assert synthesizer.search_counters["pseudocost samples"] > 0
    assert synthesizer.pseudocost(0) >= 0


@pytest.mark.parametrize("checks", range(1, 8))
def test_the_bounds_of_a_stopped_eager_search_enclose_the_optimum(checks, monkeypatch):
    _, finished = run("tests/generic-maze", {})
    counter = itertools.count()
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "time_limit_reached", classmethod(lambda cls: next(counter) >= checks))
    _, result = run("tests/generic-maze", SEARCHES["eager estimate"])
    if result.stopped_by is not None:
        bounds = result.optimum_bounds
        assert bounds.lower is not None and bounds.lower <= finished.value + 1e-6
        assert result.value is None or result.value >= finished.value - 1e-6


def test_option_weights_sum_the_weights_of_the_choices_by_their_colors():
    colored_mdp, _ = load_colored_mdp("tests/generic-maze")
    colors = colored_mdp.choice_colors()
    choices = list(range(0, len(colors), 3))
    weights = [float(index) for index in range(len(choices))]
    expected = [{} for _ in range(colored_mdp.parameter_space.num_parameters)]
    for choice, weight in zip(choices, weights, strict=True):
        for parameter, option in colors[choice]:
            total, count = expected[parameter].get(option, (0.0, 0))
            expected[parameter][option] = (total + weight, count + 1)
    assert any(expected)
    assert colored_mdp.coloring.collectHoleOptionWeights(choices, weights) == expected
    with pytest.raises(ValueError):
        colored_mdp.coloring.collectHoleOptionWeights(choices, weights[1:])
