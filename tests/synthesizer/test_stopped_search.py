"""A search stopped by a limit before it finished: the answer is unknown, not infeasible, and the optimum comes with the bounds known on it."""

import itertools
import types

import pytest

import paynt.specification.bounds
import paynt.specification.property
import paynt.synthesizer.synthesizer
import paynt.utils.timer

from tests.helpers.models import load_colored_mdp

# the optimum of time-energy/optimality.props
LEAST_ENERGY = 4.0


@pytest.fixture
def stop_after(monkeypatch):
    """Make the time limit be reached at the given check of it, counted from 0."""

    def stop(checks):
        counter = itertools.count()
        monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "time_limit_reached", classmethod(lambda cls: next(counter) >= checks))

    return stop


def test_a_stopped_search_says_unknown_rather_than_infeasible(stop_after):
    colored_mdp, task = load_colored_mdp("tests/time-energy")
    stop_after(0)
    synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "ar")
    result = synthesizer.run()
    assert not result.success
    assert result.stopped_by == "the time limit"
    assert synthesizer.stat.get_summary_synthesis() == "feasible: unknown (search stopped by the time limit)"


@pytest.mark.parametrize("method", ["ar", "hybrid", "cegis", "onebyone"])
def test_the_bounds_of_a_stopped_search_enclose_the_optimum(stop_after, method):
    colored_mdp, task = load_colored_mdp("tests/time-energy", props_name="optimality.props")
    finished = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method).run()
    assert finished.value == pytest.approx(LEAST_ENERGY)
    assert finished.stopped_by is None and finished.optimum_bounds is None

    stop_after(2)
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method).run()
    assert result.stopped_by == "the time limit"
    bounds = result.optimum_bounds
    assert bounds.upper == result.value
    assert result.value >= LEAST_ENERGY - 1e-6
    if method in ("ar", "hybrid"):
        # the best case of the family's MDP bounds the designs not explored yet
        assert bounds.lower is not None and bounds.lower <= LEAST_ENERGY + 1e-6
    else:
        assert bounds.lower is None


def test_the_summary_of_a_stopped_search_gives_the_bounds(stop_after):
    colored_mdp, task = load_colored_mdp("tests/time-energy", props_name="optimality.props")
    stop_after(4)
    synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "ar")
    synthesizer.synthesize(keep_optimum=True, print_stats=False)
    bounds = synthesizer.optimum_bounds()
    expected = f"optimum: 4.0 (search stopped by the time limit, not proven optimal; the optimum is between {bounds.lower} and 4.0)"
    assert synthesizer.stat.get_summary_synthesis() == expected


def test_a_stopped_smpmc_search_has_not_explored_everything(stop_after):
    colored_mdp, task = load_colored_mdp("tests/generic-maze")
    stop_after(3)
    synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "smpmc")
    result = synthesizer.run()
    assert result.stopped_by == "the time limit"
    assert result.optimum_bounds == paynt.specification.bounds.Bounds(None, result.value)
    assert synthesizer.explored < colored_mdp.parameter_space.size


@pytest.mark.parametrize(
    "minimizing, found, unexplored, expected",
    [
        (True, 4.0, 2.0, (2.0, 4.0)),
        # a node not checked yet may hold a bound worse than the optimum found since
        (True, 4.0, 5.0, (4.0, 4.0)),
        (True, None, 2.0, (2.0, None)),
        (False, 4.0, 6.0, (4.0, 6.0)),
        # an infinite best case says nothing
        (False, 4.0, float("inf"), (4.0, None)),
        (False, None, None, (None, None)),
    ],
)
def test_optimum_bounds(minimizing, found, unexplored, expected):
    optimality = paynt.specification.property.construct_reward_property("energy", minimizing, "arrived")
    if found is not None:
        optimality.update_optimum(found)
    task = types.SimpleNamespace(specification=types.SimpleNamespace(optimality=optimality))
    synthesizer = paynt.synthesizer.synthesizer.Synthesizer(None, task)  # type: ignore[arg-type]
    synthesizer.stopped_by = "the time limit"
    synthesizer.unexplored_bound = unexplored
    assert synthesizer.optimum_bounds() == paynt.specification.bounds.Bounds(*expected)


def test_a_finished_search_has_no_bounds():
    task = types.SimpleNamespace(specification=types.SimpleNamespace(optimality=paynt.specification.property.construct_reward_property("energy", True, "a")))
    synthesizer = paynt.synthesizer.synthesizer.Synthesizer(None, task)  # type: ignore[arg-type]
    assert synthesizer.optimum_bounds() is None
