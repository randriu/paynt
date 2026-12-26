"""Expected failures from bugs of Storm: a mark goes once the Storm of every CI job has the fix, `pytest --runxfail` runs the tests anyway."""

from __future__ import annotations

import pytest
import stormpy.info

DEBUG_STORM = stormpy.info.storm_build_type() == "Debug"

# a conditional property of a Markov chain whose condition state is its last state: Storm reads past the end of a matrix and crashes
CONDITIONAL_DTMC_CRASH = "Storm crashes on some conditional properties of Markov chains, stormchecker/storm#1227"
# Storm's scheduler for a state that reaches the condition or the target almost surely takes a choice that does not attain the value
CONDITIONAL_SCHEDULER = "Storm's scheduler does not attain the value, stormchecker/storm#1228"
# a minimizing until with a scheduler: a Debug Storm asserts that every state of probability 0 has an action that stays among them, which a state where
# neither side holds may not have
UNTIL_DEBUG_ABORT = "a Debug Storm aborts in computeSchedulerStayingInStates on a minimizing until"
# with two or more observables written `observable "x" = expr;` (PAYNT writes the `observables ... endobservables` block of a family this way too)
OBSERVATION_VALUATIONS = "Storm gives every observable the value of the first one and prints a true boolean as nothing, stormchecker/storm#1202"

conditional_dtmc_crash = pytest.mark.xfail(run=False, reason=CONDITIONAL_DTMC_CRASH)
conditional_scheduler = pytest.mark.xfail(strict=False, reason=CONDITIONAL_SCHEDULER)
until_debug_abort = pytest.mark.xfail(DEBUG_STORM, run=False, reason=UNTIL_DEBUG_ABORT)
observation_valuations = pytest.mark.xfail(strict=True, reason=OBSERVATION_VALUATIONS)


def xfail_random_path(path):
    """A random property on this path may run into one of the crashes, so the test stops before it calls Storm."""
    if "||" in path:
        pytest.xfail(CONDITIONAL_DTMC_CRASH)
    if DEBUG_STORM and " U " in path:
        pytest.xfail(UNTIL_DEBUG_ABORT)
