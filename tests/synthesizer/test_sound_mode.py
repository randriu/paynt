"""Sound mode (--sound): every verdict is certified by Storm's bounds, a design they leave open is undecided, and what gives no bounds is refused."""

from __future__ import annotations

import pytest
import stormpy

import paynt.api
import paynt.parser.sketch
import paynt.specification.property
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


@pytest.mark.parametrize("method", ["cegis", "hybrid"])
def test_cegis_and_hybrid_are_refused(method, tmp_path):
    factory, task = load_sound("tests/smpmc-tiny", 'P>=0.1 [F "done"]', tmp_path)
    with pytest.raises(NotImplementedError, match="--sound does not support"):
        paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method)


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
