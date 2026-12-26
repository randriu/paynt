"""JANI sketches: the undefined constants of a JANI model are the holes, with the values of their types as options."""

import json

import pytest
import stormpy

import paynt.api
import paynt.colored_mdp
import paynt.dt
import paynt.mdp_family
import paynt.parser.sketch as sketch
from paynt.utils.error_handling import InvalidInputError
from tests.helpers.models import load_sketch

PRISM = """dtmc

const int A;
const int B;

module m
    s : [0..3] init 0;
    [go] s=0 -> 1/(A+2) : (s'=1) + 1-1/(A+2) : (s'=2);
    [] s=2 & B=0 -> (s'=0);
    [] s=2 & B>0 -> 1/(B+1) : (s'=0) + B/(B+1) : (s'=3);
    [] s=1 | s=3 -> true;
endmodule

label "goal" = s=1;
"""

SKETCH = PRISM.replace("const int A;", "hole int A in {0..3};").replace("const int B;", "hole int B in {0..2};")

BOUNDS = {"A": (0, 3), "B": (0, 2)}


def jani_of(tmp_path, bounds=BOUNDS):
    """The PRISM program as a JANI file whose constants have the given bounds (an unbounded int where None)."""
    (tmp_path / "program.prism").write_text(PRISM)
    program = stormpy.parse_prism_program(str(tmp_path / "program.prism"))
    document = json.loads(str(program.to_jani([])[0]))
    for constant in document["constants"]:
        low_high = bounds.get(constant["name"])
        if low_high is not None:
            constant["type"] = {"kind": "bounded", "base": "int", "lower-bound": low_high[0], "upper-bound": low_high[1]}
    return document


def load(tmp_path, document, properties='Pmax=? [F "goal"]'):
    path = tmp_path / "sketch.jani"
    path.write_text(json.dumps(document))
    return sketch.Sketch.load_sketch(str(path), None, properties=properties)


def synthesized(factory, task):
    """The value and the assignment that AR synthesizes."""
    result = paynt.api.get_synthesizer(factory, task, method="ar").run()
    assert result.value is not None  # approx(None) equals None
    return result.value, str(result.assignment)


class TestTheHolesOfAJaniSketch:
    def test_a_bounded_constant_is_a_hole_with_every_value_of_its_type(self, tmp_path):
        space = load(tmp_path, jani_of(tmp_path))[0].build().parameter_space
        options = {space.parameter_name(p): list(space.parameter_to_option_labels[p]) for p in range(space.num_parameters)}
        assert options == {"A": ["0", "1", "2", "3"], "B": ["0", "1", "2"]}

    def test_a_boolean_constant_is_a_hole_with_both_values(self, tmp_path):
        document = jani_of(tmp_path)
        document["constants"].append({"name": "C", "type": "bool"})
        space = load(tmp_path, document)[0].build().parameter_space
        assert list(space.parameter_to_option_labels[space.num_parameters - 1]) == ["false", "true"]

    def test_a_constant_without_bounds_is_rejected(self, tmp_path):
        with pytest.raises(InvalidInputError, match="undefined constant B"):
            load(tmp_path, jani_of(tmp_path, {"A": (0, 3)}))


def test_a_jani_sketch_is_the_family_of_its_prism_sketch(tmp_path):
    (tmp_path / "sketch.templ").write_text(SKETCH)
    from_prism = sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), None, properties='Pmax=? [F "goal"]')
    from_jani = load(tmp_path, jani_of(tmp_path))
    assert type(from_jani[0]) is type(from_prism[0]) is paynt.colored_mdp.IdentityColoredMdpFactory
    assert from_jani[0].build().parameter_space.size == from_prism[0].build().parameter_space.size == 12
    value_jani, assignment_jani = synthesized(*from_jani)
    value_prism, assignment_prism = synthesized(*from_prism)
    assert value_jani == pytest.approx(value_prism)
    assert assignment_jani == assignment_prism


def test_the_example_jani_sketch():
    """The cheapest design of models/tests/jani-retransmission that delivers all frames with probability 0.99, worked out in its description."""
    value, assignment = synthesized(*load_sketch("tests/jani-retransmission", "sketch.jani"))
    assert assignment == "MAX=2, CODE=true"
    assert value == pytest.approx(2 * 1.11 * (1 + 0.999 + 0.999**2 + 0.999**3))


def test_a_jani_sketch_may_call_functions(tmp_path):
    """The unfolder substitutes the options into the edges, which it cannot do inside a call."""
    document = jani_of(tmp_path)
    document["features"] = sorted({*document.get("features", []), "functions"})
    document["functions"] = [
        {
            "name": "half",
            "type": "real",
            "parameters": [{"name": "a", "type": "int"}],
            "body": {"op": "/", "left": 1, "right": {"op": "+", "left": "a", "right": 2}},
        }
    ]
    for edge in document["automata"][0]["edges"]:
        for destination in edge["destinations"]:
            probability = destination.get("probability", {}).get("exp")
            if probability == {"op": "/", "left": 1, "right": {"op": "+", "left": "A", "right": 2}}:
                destination["probability"]["exp"] = {"op": "call", "function": "half", "args": ["A"]}
    assert "call" in json.dumps(document)
    value_calls, _ = synthesized(*load(tmp_path, document))
    value_plain, _ = synthesized(*load(tmp_path, jani_of(tmp_path)))
    assert value_calls == pytest.approx(value_plain)


def test_an_mdp_sketch_gives_a_family_of_mdps(tmp_path):
    document = jani_of(tmp_path)
    document["type"] = "mdp"
    assert type(load(tmp_path, document)[0]) is paynt.mdp_family.MdpFamilyColoredMdpFactory


def test_a_jani_mdp_without_holes_gives_a_decision_tree_task(tmp_path):
    document = jani_of(tmp_path)
    document["type"] = "mdp"
    document["constants"] = [{"name": "A", "type": "int", "value": 1}, {"name": "B", "type": "int", "value": 2}]
    assert type(load(tmp_path, document)[0]) is paynt.dt.DtColoredMdpFactory


def test_a_json_file_that_is_not_jani_is_read_as_another_format(tmp_path):
    path = tmp_path / "sketch.jani"
    path.write_text("{}")
    with pytest.raises(InvalidInputError, match="cannot read the sketch"):
        sketch.Sketch.load_sketch(str(path), None, properties='Pmax=? [F "goal"]')


def test_the_properties_of_the_jani_file_are_not_read(tmp_path):
    document = jani_of(tmp_path)
    document["properties"] = [
        {
            "name": "best",
            "expression": {
                "op": "filter",
                "fun": "values",
                "values": {"op": "Pmax", "exp": {"op": "U", "left": True, "right": {"op": "=", "left": "s", "right": 1}}},
                "states": {"op": "initial"},
            },
        }
    ]
    path = tmp_path / "sketch.jani"
    path.write_text(json.dumps(document))
    with pytest.raises(InvalidInputError, match="properties file"):
        sketch.Sketch.load_sketch(str(path), None)


def test_a_bound_is_a_constraint(tmp_path):
    factory, task = load(tmp_path, jani_of(tmp_path), properties="P>=0.4 [F s=1]")
    assert task.specification.optimality is None and len(task.specification.constraints) == 1
    # P(goal) is 1/(A+2) when B=0 and grows with B: A=0 reaches 1/2 >= 0.4, A=3 never does
    synthesizer = paynt.api.get_synthesizer(factory, task, method="ar")
    assert synthesizer.synthesize() is not None
