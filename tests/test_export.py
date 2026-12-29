"""The exports of a result: the JSON read back decides the model on its own, and the chain it induces has the value of the result."""

import json
import shutil

import graphviz
import numpy
import pytest
import stormpy

import paynt.api
import paynt.parameter_space.parameter_space
import paynt.utils.timer

from tests.helpers.models import get_sketch_paths, load_sketch
from tests.helpers.storm_bugs import observation_valuations


@pytest.fixture(autouse=True)
def global_timer(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
    paynt.utils.timer.GlobalTimer.start(60)


def solve(project, props_name="sketch.props", method="ar", task_kwargs=None, use_exact=False, properties=None, **options):
    factory, task = load_sketch(project, props_name=props_name, task_kwargs=task_kwargs, use_exact=use_exact, properties=properties)
    return paynt.api.get_synthesizer(factory, task, method, **options).run()


def exported(result, folder):
    result.export(str(folder / "result"))
    return json.loads((folder / "result.json").read_text())


def valuation(model, state):
    return json.loads(str(model.state_valuations.to_json(state)))


def follow_tree(node, values):
    """The leaf of a tree in JSON for the values of the variables."""
    while "variable" in node:
        value = values[node["variable"]]
        holds = value <= node["at_most"] if "at_most" in node else value
        node = node["then"] if holds else node["else"]
    return node


def value_of(model, decide, goal, reward=None):
    """The value of a controller from the initial state: the probability of reaching goal, or the expected reward until then.

    :param decide: (state, node) -> (action, next node), for a state with several actions
    """
    rows, queue = {}, [(model.initial_states[0], 0)]
    while queue:
        state, node = queue.pop()
        if (state, node) in rows or goal(state):
            continue
        first, last = model.nondeterministic_choice_indices[state], model.nondeterministic_choice_indices[state + 1]
        choice, following = first, node
        successors = {entry.column for entry in model.transition_matrix.get_row(first)}
        if last - first > 1 or successors != {state}:
            action, following = decide(state, node)
            if last - first > 1:
                [choice] = [choice for choice in range(first, last) if action in model.choice_labeling.get_labels_of_choice(choice)]
        rows[state, node] = choice, [((entry.column, following), entry.value) for entry in model.transition_matrix.get_row(choice)]
        queue += [successor for successor, _probability in rows[state, node][1]]
    # the pairs that reach the goal, the others have value 0
    reaching = set()
    while True:
        more = {pair for pair, (_, row) in rows.items() if any(goal(successor[0]) or successor in reaching for successor, _ in row)}
        if more == reaching:
            break
        reaching = more
    index = {pair: number for number, pair in enumerate(sorted(reaching))}
    matrix, right = numpy.eye(len(index)), numpy.zeros(len(index))
    for pair, number in index.items():
        choice, row = rows[pair]
        right[number] = 0 if reward is None else reward[choice]
        for successor, probability in row:
            if successor in index:
                matrix[number, index[successor]] -= probability
            elif goal(successor[0]) and reward is None:
                right[number] += probability
    assert reward is None or len(reaching) == len(rows)
    return numpy.linalg.solve(matrix, right)[index[model.initial_states[0], 0]]


def test_a_sketch_exports_the_values_of_its_holes(tmp_path):
    result = solve("tests/time-energy", props_name="optimality.props")
    data = exported(result, tmp_path)
    assert data["success"] and data["value"] == 4 and data["optimum_bounds"] == {"lower": 4, "upper": 4}
    assert data["specification"] == ['R{"time"}<=4 [F "arrived"]', 'R{"energy"}min=? [F "arrived"]']
    assert data["assignment"] in [{"FIRST": 0, "SECOND": 2}, {"FIRST": 1, "SECOND": 1}, {"FIRST": 2, "SECOND": 0}]
    assert [path.name for path in tmp_path.iterdir()] == ["result.json"]


def test_an_exact_value_is_exported_as_a_fraction(tmp_path):
    data = exported(solve("tests/mdp-family-correlated", use_exact=True), tmp_path)
    assert data["value"] == "9/20"


def test_an_infeasible_specification_is_exported(tmp_path):
    data = exported(solve("tests/time-energy", props_name="infeasible.props"), tmp_path)
    assert not data["success"] and data["stopped_by"] is None and "assignment" not in data


@pytest.mark.parametrize("fsc_synthesis", [False, True])
def test_the_rules_of_an_fsc_are_the_controller(tmp_path, fsc_synthesis):
    """Dt-fsc: 2 nodes win always.

    With growing memory, larger controllers are searched after the best one is found.
    """
    paynt.utils.timer.GlobalTimer.start(3)
    result = solve("tests/dt-fsc", task_kwargs={"memory_size": 1 if fsc_synthesis else 2}, fsc_synthesis=fsc_synthesis)
    data = exported(result, tmp_path)
    pomdp = load_sketch("tests/dt-fsc")[0].pomdp
    rules = {(rule["node"], rule["observation_id"]): rule for rule in data["fsc"]["rules"]}
    used = set()

    def decide(state, node):
        rule = rules[node, pomdp.observations[state]]
        assert rule["observation"].items() <= valuation(pomdp, state).items()
        used.add((node, pomdp.observations[state]))
        return rule["action"], rule["next_node"]

    assert value_of(pomdp, decide, lambda state: valuation(pomdp, state)["won"]) == pytest.approx(1)
    # and no other rules
    assert used == set(rules)
    if shutil.which("dot"):
        assert (tmp_path / "result.png").stat().st_size > 0


@observation_valuations
def test_the_rules_of_an_fsc_name_observables_given_by_expressions():
    rules = solve("tests/pomdp-maze").fsc.rules()
    names = {json.dumps(rule["observation"]) for rule in rules}
    assert len(names) == len({rule["observation_id"] for rule in rules})


@pytest.mark.parametrize("fsc_with_trees", [False, True])
def test_a_tree_over_a_pomdp_has_the_next_node_in_its_leaves(tmp_path, fsc_with_trees):
    kwargs = {"tree_depth": 2, "memory_size": 2, "fsc_with_trees": fsc_with_trees}
    data = exported(solve("tests/dt-fsc", task_kwargs=kwargs), tmp_path)
    pomdp = load_sketch("tests/dt-fsc")[0].pomdp

    def decide(state, node):
        values = {**valuation(pomdp, state), "mem": node}
        leaf = follow_tree(data["fsc"]["trees"][node] if fsc_with_trees else data["tree"], values)
        return leaf["action"], leaf["next_node"]

    assert value_of(pomdp, decide, lambda state: valuation(pomdp, state)["won"]) == pytest.approx(1)
    assert data["value"] == pytest.approx(1)
    # the .png needs the program dot
    assert {path.suffix for path in tmp_path.iterdir()} - {".png"} == {".json", ".txt", ".dot"}


def test_the_exported_tree_is_the_policy(tmp_path):
    data = exported(solve("tests/dt-maze", task_kwargs={"tree_depth": 2}), tmp_path)
    mdp = load_sketch("tests/dt-maze")[0].underlying_mdp
    value = value_of(
        mdp,
        lambda state, _node: (follow_tree(data["tree"], valuation(mdp, state))["action"], 0),
        lambda state: (valuation(mdp, state)["x"], valuation(mdp, state)["y"]) == (2, 0),
        mdp.reward_models["steps"].state_action_rewards,
    )
    assert value == pytest.approx(data["value"])


def value_in_environment(environment, policy, folder):
    """The probability that an exported policy reaches the goal of mdp-family-correlated for h=environment."""
    path = folder / "environment.prism"
    with open(get_sketch_paths("tests/mdp-family-correlated")[0]) as sketch:
        path.write_text(sketch.read().replace("hole int h in {0..1};", f"const int h = {environment};"))
    options = stormpy.BuilderOptions()
    options.set_build_state_valuations(True)
    options.set_build_choice_labels(True)
    mdp = stormpy.build_model(stormpy.parse_prism_program(str(path)), options=options)

    def decide(state, _node):
        [action] = [rule["action"] for rule in policy if rule["state"].items() <= valuation(mdp, state).items()] or [None]
        return action, 0

    return value_of(mdp, decide, lambda state: valuation(mdp, state)["s"] == 2)


@pytest.mark.parametrize("method", ["ar", "smpmc"])
def test_a_robust_policy_is_exported_with_its_environments(tmp_path, method):
    """The best worst case is 0.45 (worked out in the sketch)."""
    data = exported(solve("tests/mdp-family-correlated", method=method), tmp_path)
    assert data["for_all"] == {"h": [0, 1]}
    assert "assignment" not in data
    assert min(value_in_environment(environment, data["policy"], tmp_path) for environment in [0, 1]) == pytest.approx(0.45)


def test_every_environment_finds_its_policy_in_an_exported_policy_tree(tmp_path):
    """No policy reaches the goal with 1/2 in both environments, each has one of its own."""
    data = exported(solve("tests/mdp-family-correlated", properties='P>=0.5 [F "goal"]', policy_tree=True), tmp_path)
    assert data["policy_tree"]["parameter"] == "h"
    for branch in data["policy_tree"]["branches"]:
        [environment] = branch["values"]
        assert value_in_environment(environment, data["policies"][branch["node"]["policy"]], tmp_path) >= 0.5
    assert sorted(branch["values"] for branch in data["policy_tree"]["branches"]) == [[0], [1]]


def test_an_environment_without_a_policy_is_exported_as_such():
    result = solve("tests/mdp-family-correlated", properties='P>=0.9 [F "goal"]', policy_tree=True)
    assert result.to_json()["policy_tree"] == {"policy": None}


def test_without_graphviz_the_other_files_are_written(tmp_path, monkeypatch, caplog):
    def pipe(*args, **kwargs):
        raise graphviz.ExecutableNotFound(["dot"])

    monkeypatch.setattr(graphviz.Digraph, "pipe", pipe)
    exported(solve("tests/dt-maze", task_kwargs={"tree_depth": 1}), tmp_path)
    assert {path.suffix for path in tmp_path.iterdir()} == {".json", ".txt", ".dot"}
    assert "not installed" in caplog.text


def test_parameters_of_one_name_are_all_exported():
    space = paynt.parameter_space.parameter_space.ParameterSpace()
    for labels in (["1", "0.5"], ["true", "go"], [7]):
        space.add_parameter("p", labels)
    assert space.to_dict() == {"p": [1, 0.5], "p#2": [True, "go"], "p#3": 7}
