"""A search stopped by a limit before it finished: the answer is unknown, not infeasible, and the optimum comes with the bounds known on it."""

import itertools
import types

import pytest
import z3

import paynt.api
import paynt.dt
import paynt.specification.bounds
import paynt.specification.property
import paynt.synthesizer.synthesizer
import paynt.utils.timer

from tests.helpers.models import load_colored_mdp, load_sketch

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
    assert synthesizer.stat.get_summary_synthesis() == "feasible: unknown (search stopped early)"


@pytest.mark.parametrize("method", ["ar", "hybrid", "cegis", "onebyone"])
def test_the_bounds_of_a_stopped_search_enclose_the_optimum(stop_after, method):
    colored_mdp, task = load_colored_mdp("tests/time-energy", props_name="optimality.props")
    finished = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method).run()
    assert finished.value == pytest.approx(LEAST_ENERGY)
    assert finished.stopped_by is None
    assert finished.optimum_bounds == paynt.specification.bounds.Bounds(finished.value, finished.value)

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
    expected = f"optimum: 4.0 (search stopped early, not proven optimal)\nbounds: [{bounds.lower}, 4.0]"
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
        (False, None, None, None),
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
    assert synthesizer.optimum_bounds() == (None if expected is None else paynt.specification.bounds.Bounds(*expected))


def synthesizer_with_optimum(optimum, epsilon=0.0):
    optimality = paynt.specification.property.construct_reward_property("energy", True, "a")
    optimality.epsilon = epsilon
    if optimum is not None:
        optimality.update_optimum(optimum)
    task = types.SimpleNamespace(specification=types.SimpleNamespace(optimality=optimality))
    return paynt.synthesizer.synthesizer.Synthesizer(None, task)  # type: ignore[arg-type]


def test_a_finished_search_without_an_optimum_has_no_bounds():
    assert synthesizer_with_optimum(None).optimum_bounds() is None


def test_a_finished_search_is_bounded_by_the_epsilon():
    # designs within 10 % of the optimum were not searched for
    bounds = synthesizer_with_optimum(4.0, epsilon=0.1).optimum_bounds()
    assert bounds.lower == pytest.approx(3.6) and bounds.upper == 4.0


def test_a_stopped_search_is_bounded_by_the_epsilon_too():
    synthesizer = synthesizer_with_optimum(4.0, epsilon=0.1)
    synthesizer.stopped_by = "the time limit"
    synthesizer.unexplored_bound = 3.8
    assert synthesizer.optimum_bounds().lower == pytest.approx(3.6)


@pytest.mark.parametrize("method", ["ar", "hybrid", "cegis", "onebyone", "smpmc"])
def test_sigint_stops_the_search(method, monkeypatch):
    colored_mdp, task = load_colored_mdp("tests/smpmc-tiny", props_name="optimality.props")
    monkeypatch.setattr(paynt.utils.timer.Interrupt, "requested", True)
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method).run()
    assert result.stopped_by == "SIGINT"


def test_sigint_that_z3_catches_stops_smpmc(monkeypatch):
    """Z3 answers unknown when SIGINT comes during a check: the search stops as if PAYNT had caught it."""
    colored_mdp, task = load_colored_mdp("tests/smpmc-tiny", props_name="optimality.props")
    monkeypatch.setattr(z3.Solver, "check", lambda solver, *args: z3.unknown)
    monkeypatch.setattr(z3.Solver, "reason_unknown", lambda solver: "interrupted from keyboard")
    with paynt.utils.timer.Interrupt.catching():
        result = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "smpmc").run()
    assert result.stopped_by == "SIGINT"


@pytest.fixture
def sigint(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", paynt.utils.timer.Timer())
    monkeypatch.setattr(paynt.utils.timer.Interrupt, "requested", True)


class TestRunsOfSeveralSearches:
    """The result of a run that makes several searches says that it stopped early."""

    def test_a_tree(self, sigint):
        factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2})
        assert paynt.dt.DtSynthesizer(factory, task).run().stopped_by == "SIGINT"

    def test_dtnest(self, sigint, caplog):
        caplog.set_level("INFO")
        factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2})
        assert paynt.api.get_synthesizer(factory, task, dtnest=True).run().stopped_by == "SIGINT"
        assert "search stopped early" in caplog.messages[-1]

    def test_a_policy_tree(self, sigint):
        factory, task = load_sketch("tests/mdp-family-rocks-4-2")
        result = paynt.api.get_synthesizer(factory, task).run()
        assert result.stopped_by == "SIGINT" and not result.success

    def test_the_memory_sizes(self, sigint):
        factory, task = load_sketch("tests/pomdp-maze")
        assert paynt.api.get_synthesizer(factory, task, fsc_synthesis=True).run().stopped_by == "SIGINT"


# the value of the optimal scheduler of dt-maze, which minimizes
DT_MAZE_SCHEDULER = 6.88946


def test_a_finished_tree_search_has_the_optimum(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", paynt.utils.timer.Timer())
    factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2})
    result = paynt.dt.DtSynthesizer(factory, task).run()
    assert result.stopped_by is None
    assert result.optimum_bounds == paynt.specification.bounds.Bounds(result.value, result.value)


def test_trees_not_searched_are_bounded_by_the_optimal_scheduler(monkeypatch):
    """SIGINT after the trees of depth 0: those of depths 1 and 2 are not searched."""
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", paynt.utils.timer.Timer())
    count_search = paynt.dt.DtSynthesizer.count_search

    def count_and_stop(synthesizer, stat, label=None):
        count_search(synthesizer, stat, label)
        monkeypatch.setattr(paynt.utils.timer.Interrupt, "requested", True)

    monkeypatch.setattr(paynt.dt.DtSynthesizer, "count_search", count_and_stop)
    factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2, "tree_enumeration": True})
    result = paynt.dt.DtSynthesizer(factory, task).run()
    assert result.stopped_by == "SIGINT"
    assert result.tree.get_depth() == 0
    assert result.optimum_bounds.upper == result.value
    assert result.optimum_bounds.lower == pytest.approx(DT_MAZE_SCHEDULER, rel=1e-4)
