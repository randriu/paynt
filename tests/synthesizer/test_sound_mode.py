"""Sound mode (--sound): every verdict is certified by Storm's bounds, a design they leave open is undecided, and what gives no bounds is refused."""

from __future__ import annotations

import pytest
import stormpy

import paynt.api
import paynt.parser.sketch
import paynt.specification.property
import paynt.specification.property_result
import paynt.synthesizer.conflict_generator.auto
import paynt.synthesizer.search_node
import paynt.synthesizer.synthesizer
import paynt.utils.error_handling

from tests.helpers.models import get_sketch_paths, load_sketch


def load_sound(project, prop_text, tmp_path, sketch_name="sketch.templ"):
    props_path = tmp_path / "case.props"
    props_path.write_text(prop_text + "\n")
    return paynt.parser.sketch.Sketch.load_sketch(get_sketch_paths(project, sketch_name)[0], str(props_path), sound=True)


@pytest.fixture(autouse=True)
def default_mode_afterwards():
    yield
    paynt.specification.property.Property.sound = False
    paynt.specification.property.Property.initialize()


@pytest.mark.parametrize("method", ["onebyone", "ar", "smpmc"])
def test_a_threshold_a_conditional_value_cannot_be_told_from_leaves_the_design_undecided(method, tmp_path, caplog):
    """The conditional value is 0.5, which Storm gives only to its precision."""
    caplog.set_level("INFO")
    factory, task = load_sound("tests/conditional", 'P>=0.5 [F "goal" || F "condition"]', tmp_path)
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method).run()
    assert not result.success
    assert sum(parameter_space.size for parameter_space in result.undecided) == 1
    assert "feasible: unknown" in caplog.text


def test_ar_refines_where_the_iteration_cap_stops_a_check(tmp_path, monkeypatch):
    """With one iteration, value iteration stops before it converges on most nodes: the optimum, 4 units of energy, is still found."""
    monkeypatch.setattr(paynt.specification.property.Property, "max_minmax_iterations", 1)
    factory, task = paynt.parser.sketch.Sketch.load_sketch(*get_sketch_paths("tests/time-energy", props_name="optimality.props"), sound=True)
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "ar").run()
    assert result.value == pytest.approx(4.0)
    assert not result.undecided


# only H0=1, H1=0 reaches "goal", with probability 0.5 through a loop that value iteration needs many iterations for
SLOW_GOAL = """{model_type}

hole int H0 in {{0,1}};
hole int H1 in {{0,1}};

module m
    s : [0..5] init 0;
    [fail0] s=0 & H0=0 -> (s'=5);
    [go0] s=0 & H0=1 -> (s'=1);
    [go1] s=1 & H1=0 -> (s'=2);
    [fail1] s=1 & H1=1 -> (s'=5);
    [] s=2 -> (s'=3);
    {mdp_only}[idle] s=2 -> (s'=3);
    [] s=3 -> 0.998 : (s'=2) + 0.001 : (s'=4) + 0.001 : (s'=5);
    [] s>=4 -> true;
endmodule

label "goal" = s=4;
"""


def load_slow_goal(tmp_path, model_type):
    """In the MDP, the idle choice, which no hole decides, leaves every design an MDP."""
    (tmp_path / "sketch.templ").write_text(SLOW_GOAL.format(model_type=model_type, mdp_only="" if model_type == "mdp" else "// "))
    (tmp_path / "sketch.props").write_text('P>=0.4 [F "goal"]')
    return paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"), sound=True)


def test_a_conflict_takes_no_frontier_from_a_family_check_the_cap_stops(tmp_path, monkeypatch):
    """Stopped after one iteration, the family's best case is far below 0.4 and has no upper bound, so it bounds no state."""
    monkeypatch.setattr(paynt.specification.property.Property, "max_minmax_iterations", 1)
    factory, task = load_slow_goal(tmp_path, "dtmc")
    colored_mdp = factory.build()
    space = colored_mdp.parameter_space
    node = paynt.synthesizer.search_node.SearchNode(space)
    node.mdp, node.selected_choices = colored_mdp.build(space)
    prop = task.specification.constraints[0]
    family = paynt.specification.property_result.MdpPropertyResult(prop, primary=node.mdp.model_check_property(prop))
    assert family.primary.value < 0.4 and not family.primary.result.has_upper_bounds()

    generator = paynt.synthesizer.conflict_generator.auto.ConflictGeneratorAuto(colored_mdp, task)
    generator.initialize()
    assignment = space.assume_options_copy([[1], [1]])
    [conflict] = generator.construct_conflicts(node, assignment, colored_mdp.build_assignment(assignment), [(0, prop, family)])
    assert conflict == [0, 1]


# the loop reaches H0's state with probability 0.5, then H0=0 reaches "goal"; the idle choice, which no hole decides, leaves every design an MDP
LOOP_FIRST = """mdp

hole int H0 in {0,1};

module m
    s : [0..4] init 0;
    [] s=0 -> (s'=1);
    [idle] s=0 -> (s'=1);
    [] s=1 -> 0.998 : (s'=0) + 0.001 : (s'=2) + 0.001 : (s'=4);
    [stay] s=2 & H0=0 -> (s'=3);
    [fail] s=2 & H0=1 -> (s'=4);
    [] s>=3 -> true;
endmodule

label "goal" = s=3;
"""


def test_a_conflict_needs_a_violation_the_bounds_show(tmp_path, monkeypatch):
    """Stopped after one iteration, the loop alone seems to violate P>=0.4, but nothing bounds it from above."""
    monkeypatch.setattr(paynt.specification.property.Property, "max_minmax_iterations", 1)
    (tmp_path / "sketch.templ").write_text(LOOP_FIRST)
    (tmp_path / "sketch.props").write_text('P>=0.4 [F "goal"]')
    factory, task = paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"), sound=True)
    colored_mdp = factory.build()
    space = colored_mdp.parameter_space
    node = paynt.synthesizer.search_node.SearchNode(space)
    node.mdp, node.selected_choices = colored_mdp.build(space)
    generator = paynt.synthesizer.conflict_generator.auto.ConflictGeneratorAuto(colored_mdp, task)
    generator.initialize()
    assignment = space.assume_options_copy([[1]])
    request = (0, task.specification.constraints[0], None)
    [conflict] = generator.construct_conflicts(node, assignment, colored_mdp.build_assignment(assignment), [request])
    assert conflict == [0]


def test_hybrid_finds_the_design_where_the_cap_stops_the_family_s_check(tmp_path, monkeypatch):
    monkeypatch.setattr(paynt.specification.property.Property, "max_minmax_iterations", 1)
    factory, task = load_slow_goal(tmp_path, "dtmc")
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "hybrid").run()
    assert str(result.assignment) == "H0=1, H1=0"


@pytest.mark.parametrize("method", ["cegis", "hybrid"])
def test_a_design_whose_own_check_the_cap_stops_is_undecided(method, tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(paynt.specification.property.Property, "max_minmax_iterations", 1)
    factory, task = load_slow_goal(tmp_path, "mdp")
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method).run()
    assert not result.success
    assert [str(parameter_space) for parameter_space in result.undecided] == ["H0=1, H1=0"]
    assert "feasible: unknown" in caplog.text


def test_a_discounted_reward_is_refused():
    specification = paynt.specification.property.construct_specification(stormpy.parse_properties('R{"r"}max=? [Cdiscount=9/10]'))
    with pytest.raises(NotImplementedError, match="discounted rewards"):
        paynt.utils.error_handling.require_sound_specification(specification, sound=True)
    paynt.utils.error_handling.require_sound_specification(specification, sound=False)


def test_a_conditional_property_is_trusted_with_a_warning(caplog):
    specification = paynt.specification.property.construct_specification(stormpy.parse_properties('Pmax=? [F "goal" || F "condition"]'))
    paynt.utils.error_handling.require_sound_specification(specification, sound=True)
    assert "trusted to the model checking precision" in caplog.text


def test_sound_mode_checks_a_conditional_property_by_restart():
    paynt.specification.property.Property.sound = True
    assert paynt.specification.property.Property.sound_conditional_algorithm() == "restart"


def test_dtnest_is_refused():
    factory, task = load_sketch("tests/dt-maze", sound=True)
    with pytest.raises(NotImplementedError, match="--dtnest"):
        paynt.api.get_synthesizer(factory, task, dtnest=True)
