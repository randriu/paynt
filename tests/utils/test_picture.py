"""The pictures of models, see paynt.api.Problem.to_graphviz."""

import re

import pytest

import paynt.api
import paynt.parameter_space.parameter_space
import paynt.utils.coloring_builder
import paynt.utils.picture

from tests.helpers.models import get_sketch_paths

SPEEDS = ["fast", "slow"]
ENERGY = 'R{"energy"}min=? [F "arrived"]'
BLUE = f'color="{paynt.utils.picture.COLOR_OF_SOLUTION}"'
GRAY = f'color="{paynt.utils.picture.COLOR_OF_REST}"'


def trip(threshold):
    """The trips of time-energy (stages s=0, 1, and 2 for arrived), driven fast or slowly; with a threshold, fast below the parameter and slowly above."""
    mdp = paynt.api.build_model(get_sketch_paths("tests/time-energy", "tree.templ")[0])
    space = paynt.parameter_space.parameter_space.ParameterSpace()
    space.add_parameter("p", [0, 1, 2] if threshold else SPEEDS)
    builder = paynt.utils.coloring_builder.ColoringBuilder.for_model(mdp, space)
    for speed in SPEEDS:
        below = builder.state_variable("s") < builder.parameter("p") if threshold else None
        color = builder.option_is("p", speed) if not threshold else below if speed == "fast" else builder.state_variable("s") >= builder.parameter("p")
        builder.color(builder.choices(speed), color)
    return paynt.api.from_coloring(mdp, space, builder.build(), ENERGY), space


def edges(picture, *texts):
    return [line for line in picture.source.splitlines() if "->" in line and all(text in line for text in texts)]


def test_the_choices_have_the_names_of_their_actions_and_colors():
    source = trip(threshold=False)[0].to_graphviz()
    for speed in SPEEDS:
        assert len(edges(source, f"<{speed}<br/>", f">p={speed}</font>")) == 2
    assert len(edges(source, "<medium>")) == 2
    # nothing is highlighted, the only color is that of the names
    assert "penwidth" not in source.source and GRAY not in source.source


@pytest.mark.parametrize("threshold", [False, True])
def test_a_solution_is_highlighted(threshold):
    problem, space = trip(threshold)
    # "slow", or fast in stage 0 only
    picture = problem.to_graphviz(space.construct_assignment([1]))
    highlighted = [match[1] for line in edges(picture, "penwidth") if (match := re.search(r"label=<(\w+)[<>]", line))]
    assert sorted(set(highlighted) - {"medium"}) == (["fast", "slow"] if threshold else ["slow"])
    assert len(edges(picture, "<fast", GRAY)) == (1 if threshold else 2)
    alone = problem.to_graphviz(space.construct_assignment([1]), others=False)
    assert GRAY not in alone.source and "penwidth" not in alone.source
    assert len(edges(alone, "<fast")) == (1 if threshold else 0)


def test_the_states_that_look_the_same_have_the_same_fill():
    """Dt-pomdp: the color of the light is hidden."""
    problem = paynt.api.load(get_sketch_paths("tests/dt-pomdp")[0])
    pomdp = problem.factory.pomdp
    fills = {int(match[1]): match[2] for match in re.finditer(r'^\t(\d+) \[.*fillcolor="(#\w+)"', problem.to_graphviz().source, re.MULTILINE)}
    observations = list(pomdp.observations)
    assert set(fills) == {state for state, observation in enumerate(observations) if observations.count(observation) > 1}
    for state, fill in fills.items():
        for other, other_fill in fills.items():
            assert (fill == other_fill) == (observations[state] == observations[other])


def test_a_sketch_is_drawn_without_what_its_translation_adds():
    problem = paynt.api.load(get_sketch_paths("tests/time-energy")[0])
    assignment = problem.factory.build().parameter_space.pick_any()
    source = problem.to_graphviz(assignment, others=False).source
    assert "_loc_" not in source
    assert "time=" not in source and "energy=" not in source


def test_what_cannot_be_drawn_is_refused():
    with pytest.raises(ValueError, match="162 states would not be readable"):
        paynt.api.load(get_sketch_paths("tests/mdp-family-rocks-4-2")[0]).to_graphviz()
    problem = paynt.api.load(get_sketch_paths("tests/time-energy", "tree.templ")[0], properties=ENERGY)
    assert "arrived" in problem.to_graphviz().source
    with pytest.raises(NotImplementedError, match="Result.to_graphviz draws"):
        problem.to_graphviz(trip(False)[1])
