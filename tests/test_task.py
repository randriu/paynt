import math

import pytest
import stormpy

import paynt.api
import paynt.task

from tests.helpers.models import load_sketch


def _reachability_properties():
    return stormpy.parse_properties('Pmax=? [F "goal"]')


class TestSynthesisTask:
    def test_specification_is_constructed_from_properties(self):
        task = paynt.task.SynthesisTask(_reachability_properties())
        assert task.specification.num_properties == 1
        assert task.specification.has_optimality

    def test_get_property_matches_specification(self):
        task = paynt.task.SynthesisTask(_reachability_properties())
        assert task.get_property() is task.specification.all_properties()[0]

    def test_from_specification_wraps_without_reparsing(self):
        original = paynt.task.SynthesisTask(_reachability_properties(), timeout=10, use_exact=False)
        wrapped = paynt.task.SynthesisTask.from_specification(original.specification, timeout=99, use_exact=False)
        assert wrapped.specification is original.specification
        assert wrapped.timeout == 99

    def test_from_specification_keeps_the_robust_synthesis_fields(self):
        original = paynt.task.SynthesisTask(_reachability_properties())
        wrapped = paynt.task.SynthesisTask.from_specification(original.specification, forall_pattern="^o", verify_robust=True)
        assert wrapped.forall_pattern == "^o"
        assert wrapped.verify_robust is True

    @pytest.mark.parametrize("direction", ["min", "max"])
    def test_an_exact_reward_objective_starts_without_a_bound(self, direction):
        """Every finite value improves on it, an infinite one (a design that does not surely reach the target) does not."""
        task = paynt.task.SynthesisTask(stormpy.parse_properties(f'R{{"steps"}}{direction}=? [F "goal"]'), use_exact=True)
        optimality = task.specification.optimality
        assert optimality.improves_optimum(stormpy.Rational(10**6))
        assert optimality.improves_optimum(stormpy.Rational(0))
        assert not optimality.improves_optimum(math.inf)


class TestSolvingATaskAgain:
    """A run updates a copy of the specification, the optimum found so far, so that the same task can be solved again."""

    @pytest.mark.parametrize(
        ("project", "props_name", "method", "task_kwargs"),
        [
            ("tests/smpmc-tiny", "optimality.props", "ar", {}),
            ("tests/smpmc-tiny", "optimality.props", "smpmc", {}),
            ("tests/dt-maze", "sketch.props", "ar", {"tree_depth": 1}),
        ],
    )
    def test_a_second_run_finds_the_same(self, project, props_name, method, task_kwargs):
        factory, task = load_sketch(project, props_name=props_name, task_kwargs=task_kwargs)
        specification = task.specification
        first = paynt.api.get_synthesizer(factory, task, method).run()
        assert task.specification is specification
        assert task.specification.optimality.optimum is None
        second = paynt.api.get_synthesizer(factory, task, method).run()
        assert first.value is not None
        assert second.value == first.value

    def test_the_copy_keeps_the_properties(self):
        task = paynt.task.SynthesisTask(_reachability_properties(), use_exact=True)
        with task.specification_copy():
            task.specification.optimality.update_optimum(stormpy.Rational("1/2"))
            assert task.specification.optimality.use_exact
        assert task.specification.optimality.optimum is None
