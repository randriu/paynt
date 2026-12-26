"""Exact synthesis (--exact) of reward properties: the values are rationals, and a design of infinite expected reward is still left out."""

import pytest
import stormpy

import paynt.api

from tests.helpers.models import load_sketch


def run(project, method, props_name="sketch.props"):
    factory, task = load_sketch(project, props_name=props_name, use_exact=True)
    return paynt.api.get_synthesizer(factory, task, method).run()


@pytest.mark.parametrize("method", ["ar", "onebyone"])
class TestRewards:
    def test_a_design_of_infinite_cost_is_left_out(self, method):
        """The design that never reaches the goal costs inf, the other one 3."""
        assert run("tests/max-reward-infinite-designs", method).value == stormpy.Rational(3)

    def test_a_reward_constraint(self, method):
        """At most 4 hours, the least energy."""
        assert run("tests/time-energy", method, "optimality.props").value == stormpy.Rational(4)


def test_the_optimum_is_exact():
    """8.133857 in floating point."""
    assert run("tests/generic-maze", "ar").value == stormpy.Rational("11966062032331/1471142400000")


def test_a_pomdp():
    """71.928846 in floating point."""
    assert run("tests/pomdp-maze", "ar").value == stormpy.Rational("37403/520")


@pytest.mark.parametrize(
    ("project", "method", "policy_tree"),
    [
        ("tests/time-energy", "cegis", False),
        ("tests/time-energy", "hybrid", False),
        ("tests/dt-maze", "ar", False),
        ("tests/mdp-family-avoid-8-2-easy", "ar", True),
    ],
)
def test_an_engine_without_exact_arithmetic_says_so(project, method, policy_tree):
    factory, task = load_sketch(project, use_exact=True)
    with pytest.raises(NotImplementedError, match="exact"):
        paynt.api.get_synthesizer(factory, task, method, policy_tree=policy_tree).run()
