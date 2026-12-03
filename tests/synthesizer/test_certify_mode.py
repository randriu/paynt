"""--certify: the bounds of every check come from a Storm certificate checked against the model."""

import pytest
import stormpy
import stormpy.examples.files

import payntbind

import paynt.parser.sketch
import paynt.specification.property
import paynt.synthesizer.synthesizer
import paynt.utils.error_handling

from tests.helpers.models import get_sketch_paths


@pytest.fixture(autouse=True)
def default_mode_afterwards():
    yield
    paynt.specification.property.Property.sound = False
    paynt.specification.property.Property.certify = False
    paynt.specification.property.Property.initialize()


def die(formula_text):
    """Knuth's die, the formula, and Storm's check of it without a certificate."""
    program = stormpy.parse_prism_program(stormpy.examples.files.prism_dtmc_die)
    prop = stormpy.parse_properties(formula_text, program)[0]
    model = stormpy.build_model(program, [prop])
    paynt.specification.property.Property.initialize()
    formula = prop.get_raw_formula()
    return model, formula, stormpy.model_checking(model, formula)


def test_a_certificate_bounds_the_value_of_a_markov_chain():
    model, formula, _ = die("P=? [F s=7&d=2]")
    bounds = payntbind.synthesis.certified_bounds(paynt.specification.property.Property.environment, model, formula)
    state = model.initial_states[0]
    assert bounds.valid
    assert bounds.lower(state) <= 1 / 6 <= bounds.upper(state)
    assert bounds.upper(state) - bounds.lower(state) < 1e-3


def test_a_certified_result_gets_the_certificate_s_bounds():
    model, formula, result = die('R{"coin_flips"}=? [F "done"]')
    assert paynt.specification.property.Property.certify_result(model, formula, result)
    state = model.initial_states[0]
    assert result.get_lower_bound(state) <= 11 / 3 <= result.get_upper_bound(state)
    assert result.get_upper_bound(state) - result.get_lower_bound(state) < 1e-3
    assert result.get_lower_bound(state) <= result.get_value(state) <= result.get_upper_bound(state)


@pytest.mark.parametrize(
    "formula_text, certifiable",
    [
        ("P=? [F s=7]", True),
        ("P=? [s<7 U s=7]", True),
        ('R{"coin_flips"}=? [F "done"]', True),
        ("P=? [F<=5 s=7]", False),
        ('R{"coin_flips"}=? [C<=5]', False),
        ("LRA=? [s=7]", False),
    ],
)
def test_only_unbounded_reachability_is_certifiable(formula_text, certifiable):
    _, formula, _ = die(formula_text)
    assert payntbind.synthesis.is_certifiable(formula) is certifiable


def test_a_property_without_certificates_is_refused():
    program = stormpy.parse_prism_program(stormpy.examples.files.prism_dtmc_die)
    specification = paynt.specification.property.construct_specification(stormpy.parse_properties("P>=0.1 [F<=5 s=7]", program))
    with pytest.raises(NotImplementedError, match="--certify does not support"):
        paynt.utils.error_handling.require_sound_specification(specification, sound=True, certify=True)


NEGATIVE_REWARD_SKETCH = """dtmc
hole int X in {0,1};
module m
    s : [0..1] init 0;
    [step] s=0 -> (s'=1);
    [] s=1 -> true;
endmodule
label "done" = s=1;
rewards "cost"
    [step] true : X - 1;
endrewards
"""


@pytest.mark.parametrize("certify", [False, True])
def test_a_negative_reward_is_refused(tmp_path, certify):
    sketch_path = tmp_path / "sketch.templ"
    sketch_path.write_text(NEGATIVE_REWARD_SKETCH)
    props_path = tmp_path / "sketch.props"
    props_path.write_text('R{"cost"}min=? [F "done"]\n')
    if not certify:
        paynt.parser.sketch.Sketch.load_sketch(str(sketch_path), str(props_path))
        return
    with pytest.raises(NotImplementedError, match="--certify does not support negative rewards"):
        paynt.parser.sketch.Sketch.load_sketch(str(sketch_path), str(props_path), certify=True)


def load_time_energy(tmp_path, props):
    props_path = tmp_path / "case.props"
    props_path.write_text(props)
    return paynt.parser.sketch.Sketch.load_sketch(get_sketch_paths("tests/time-energy")[0], str(props_path), certify=True)


@pytest.mark.parametrize("method", ["ar", "cegis", "hybrid", "onebyone", "smpmc"])
def test_an_engine_finds_the_optimum_with_certified_checks(method, tmp_path, caplog):
    """With the time constraint the least energy is 4, without it (SMPMC takes a single property) 2."""
    caplog.set_level("INFO")
    props = 'R{"energy"}min=? [F "arrived"]\n'
    if method != "smpmc":
        props = 'R{"time"}<=4 [F "arrived"]\n' + props
    factory, task = load_time_energy(tmp_path, props)
    assert paynt.specification.property.Property.sound
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method).run()
    assert result.value == pytest.approx(2.0 if method == "smpmc" else 4.0)
    assert "invalid certificates: 0" in caplog.text


def test_an_invalid_certificate_leaves_the_verdict_open(tmp_path, monkeypatch):
    def invalid(model, formula, result):
        result.clear_bounds()
        return False

    monkeypatch.setattr(paynt.specification.property.Property, "certify_result", invalid)
    factory, task = load_time_energy(tmp_path, 'R{"time"}<=4 [F "arrived"]\n')
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "ar").run()
    assert not result.success
    assert result.undecided
