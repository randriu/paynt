"""Expected rewards with negative values, for which 0 is no lower bound."""

import pytest

import paynt.parser.sketch
import paynt.specification.property
import paynt.synthesizer.forall
import paynt.synthesizer.synthesizer


@pytest.fixture(autouse=True)
def default_mode_afterwards():
    yield
    paynt.specification.property.Property.sound = False
    paynt.specification.property.Property.initialize()


# X=1 gives (-1 - 0.9*2) / 0.19, X=2 gives (-2 - 0.9*1) / 0.19
SKETCH = """dtmc
hole int X in {1,2};
module m
    s : [0..2] init 0;
    [a] s=0 -> 0.9:(s'=1) + 0.1:(s'=2);
    [b] s=1 -> 0.9:(s'=0) + 0.1:(s'=2);
    [] s=2 -> true;
endmodule
label "done" = s=2;
rewards "gain"
    [a] true : -X;
    [b] true : X-3;
endrewards
"""
VALUES = {1: -2.8 / 0.19, 2: -2.9 / 0.19}


def load(tmp_path, props, **options):
    (tmp_path / "sketch.templ").write_text(SKETCH)
    (tmp_path / "sketch.props").write_text(props)
    return paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"), **options)


@pytest.mark.parametrize("method", ["ar", "onebyone", "smpmc"])
@pytest.mark.parametrize("direction, best", [("max", 1), ("min", 2)])
def test_an_engine_finds_the_optimum(method, direction, best, tmp_path):
    factory, task = load(tmp_path, f'R{{"gain"}}{direction}=? [F "done"]\n')
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method).run()
    assert result.value == pytest.approx(VALUES[best], abs=1e-3)


@pytest.mark.parametrize("by_policy_iteration", [False, True])
def test_the_bounds_of_a_family_hold(by_policy_iteration, tmp_path):
    factory, task = load(tmp_path, 'R{"gain"}min=? [F "done"]\n')
    colored_mdp = factory.build()
    mdp, _ = colored_mdp.build(colored_mdp.parameter_space)
    prop = task.specification.optimality
    if by_policy_iteration:
        with paynt.synthesizer.forall.policy_iteration():
            value = mdp.model_check_property(prop).value
    else:
        value = mdp.model_check_property(prop).value
    # the MDP may take X=2 in one state and X=1 in the other
    assert value == pytest.approx(-20.0, abs=1e-2)


@pytest.mark.parametrize("method", ["cegis", "hybrid"])
def test_counterexamples_do_not_support_them(method, tmp_path):
    factory, task = load(tmp_path, 'R{"gain"}min=? [F "done"]\n')
    with pytest.raises(NotImplementedError, match="negative rewards"):
        paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, method)


def test_sound_mode_does_not_support_them(tmp_path):
    with pytest.raises(NotImplementedError, match="--sound does not support negative rewards"):
        load(tmp_path, 'R{"gain"}min=? [F "done"]\n', sound=True)


def test_negative_rewards_of_another_property_do_not_matter(tmp_path):
    load(tmp_path, 'Pmax=? [F "done"]\n', sound=True)
    assert not paynt.specification.property.Property.negative_rewards
