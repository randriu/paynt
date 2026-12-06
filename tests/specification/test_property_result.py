import math

import pytest
import stormpy

import paynt.specification.property
import paynt.specification.property_result
from paynt.specification.bounds import Bounds, Uncertainty

from tests.helpers.models import load_sketch


class _FakeConstraintResult:
    def __init__(self, sat, primary_selection=None):
        self.sat = sat
        self.primary_selection = primary_selection


class _FakeOptimalityResult:
    def __init__(self, improves_optimum=None, value=None, can_improve=None, primary_selection=None):
        self.improves_optimum = improves_optimum
        self.value = value
        self.guaranteed_value = value
        # improves_optimum and value are read by accepting_dtmc, can_improve by undecided_results
        self.can_improve = can_improve
        self.primary_selection = primary_selection


def _spec_result(constraint_sats, optimality_result=None):
    """An MdpSpecificationResult with the given constraint verdicts (None is undecided); it inherits accepting_dtmc."""
    spec_result = paynt.specification.property_result.MdpSpecificationResult()
    spec_result.constraints_result = paynt.specification.property_result.ConstraintsResult([_FakeConstraintResult(sat) for sat in constraint_sats])
    spec_result.optimality_result = optimality_result
    return spec_result


class TestAcceptingDtmc:
    """accepting_dtmc returns the pair (accepting, improving value), so a caller has to unpack it: a tuple is always true."""

    def test_unsat_constraints_return_false_and_must_not_be_used_as_a_bare_condition(self):
        result = _spec_result(constraint_sats=[False])
        assert result.accepting_dtmc(specification=None) == (False, None)

    def test_sat_constraints_no_optimality_returns_true_and_none(self):
        result = _spec_result(constraint_sats=[True])
        assert result.accepting_dtmc(specification=None) == (True, None)

    def test_sat_constraints_optimality_not_improving_returns_false(self):
        """An assignment that satisfies the constraints but does not improve the optimum found so far is not accepted."""
        result = _spec_result(constraint_sats=[True], optimality_result=_FakeOptimalityResult(improves_optimum=False))
        accepting, improving_value = result.accepting_dtmc(specification=None)
        assert accepting is False
        assert improving_value is None

    def test_sat_constraints_optimality_improving_returns_true_and_value(self):
        result = _spec_result(constraint_sats=[True], optimality_result=_FakeOptimalityResult(improves_optimum=True, value=0.75))
        assert result.accepting_dtmc(specification=None) == (True, 0.75)


class TestUndecidedResults:
    """undecided_results lists every property still undecided: the undecided constraints in order, then the objective if it can still improve.

    Splitting
    with several constraints compares all of them (https://www.jair.org/index.php/jair/article/view/16593, Section 3.3).
    """

    def test_single_undecided_constraint_no_optimality_matches_undecided_result(self):
        spec_result = _spec_result(constraint_sats=[True, None])
        undecided_constraint = spec_result.constraints_result.results[1]
        assert spec_result.undecided_results() == [undecided_constraint]
        # with one undecided property it is the one undecided_result gives
        assert spec_result.undecided_results() == [spec_result.undecided_result()]

    def test_multiple_undecided_constraints_returned_in_ascending_index_order(self):
        spec_result = _spec_result(constraint_sats=[None, True, None])
        c0 = spec_result.constraints_result.results[0]
        c2 = spec_result.constraints_result.results[2]
        assert spec_result.undecided_results() == [c0, c2]

    def test_optimality_appended_last_when_it_can_still_improve(self):
        opt = _FakeOptimalityResult(can_improve=True)
        spec_result = _spec_result(constraint_sats=[None], optimality_result=opt)
        c0 = spec_result.constraints_result.results[0]
        assert spec_result.undecided_results() == [c0, opt]

    def test_optimality_omitted_when_it_cannot_improve(self):
        opt = _FakeOptimalityResult(can_improve=False)
        spec_result = _spec_result(constraint_sats=[None], optimality_result=opt)
        c0 = spec_result.constraints_result.results[0]
        assert spec_result.undecided_results() == [c0]

    def test_no_undecided_constraints_optimality_only_matches_undecided_result(self):
        opt = _FakeOptimalityResult(can_improve=True)
        spec_result = _spec_result(constraint_sats=[True], optimality_result=opt)
        assert spec_result.undecided_results() == [opt]
        assert spec_result.undecided_results() == [spec_result.undecided_result()]


class TestBoundsOfChecks:
    """Storm's bounds on real checks of models/tests/generic-maze, and whether they certify the verdict."""

    @staticmethod
    def maze():
        factory, task = load_sketch("tests/generic-maze")
        colored_mdp = factory.build()
        mdp, _selected_choices = colored_mdp.build(colored_mdp.parameter_space)
        return colored_mdp, task.specification.optimality, mdp

    def test_a_best_case_stopped_by_the_cap_could_wrongly_rule_out_designs(self):
        """R{"steps"}max is ~903.9 million, value iteration stops at the cap far below 1 million: no design seems to improve on it."""
        _colored_mdp, _prop, mdp = self.maze()
        prop = paynt.specification.property.construct_reward_property("steps", minimizing=False, target_label="goal")
        prop.update_optimum(1e6)

        result = mdp.model_check_property(prop)

        assert result.bounds.stopped_by_cap and result.bounds.upper is None
        assert result.bounds.lower <= result.value < 1e6
        assert (result.improves_optimum, result.improves_uncertainty) == (False, Uncertainty.CAP)

    def test_a_converged_best_case_is_certified(self):
        _colored_mdp, prop, mdp = self.maze()
        prop.update_optimum(10)

        result = mdp.model_check_property(prop)

        assert result.bounds.lower <= result.value <= result.bounds.upper
        assert result.improves_optimum is True and result.improves_uncertainty is None

    def test_the_default_solver_for_a_design_gives_no_upper_bound(self):
        colored_mdp, prop, _mdp = self.maze()
        design = colored_mdp.build_assignment(colored_mdp.parameter_space.pick_any())
        prop.update_optimum(math.inf)

        result = design.model_check_property(prop)

        assert result.bounds.upper is None and not result.bounds.stopped_by_cap
        assert (result.improves_optimum, result.improves_uncertainty) == (True, Uncertainty.NO_BOUNDS)


def _property(text):
    return paynt.specification.property.construct_specification(stormpy.parse_properties(text)).all_properties()[0]


class TestSoundVerdicts:
    """In sound mode a verdict the bounds leave open is None."""

    @pytest.fixture(autouse=True)
    def sound(self, monkeypatch):
        monkeypatch.setattr(paynt.specification.property.Property, "sound", True)

    @pytest.mark.parametrize(
        "lower, upper, sat",
        [(0.51, 0.53, True), (0.47, 0.49, False), (0.49, 0.53, None), (0.51, None, True), (None, 0.53, None), (0.5, 0.5, True)],
    )
    def test_a_constraint(self, lower, upper, sat):
        prop = _property('P>=0.5 [F "goal"]')
        value = 0.5 if lower == upper else 0.52 if sat is not False else 0.48
        result = paynt.specification.property_result.PropertyResult(prop, object(), value, bounds=Bounds(lower, upper))
        assert result.sat is sat

    def test_the_default_mode_decides_by_the_value(self, monkeypatch):
        monkeypatch.setattr(paynt.specification.property.Property, "sound", False)
        prop = _property('P>=0.5 [F "goal"]')
        result = paynt.specification.property_result.PropertyResult(prop, object(), 0.50005, bounds=Bounds(0.49995, 0.50015))
        assert result.sat is True and result.sat_uncertainty is Uncertainty.PRECISION

    def test_guaranteed_and_optimistic_values(self):
        maximizing = paynt.specification.property_result.PropertyResult(_property('Pmax=? [F "goal"]'), object(), 0.52, bounds=Bounds(0.51, 0.53))
        minimizing = paynt.specification.property_result.PropertyResult(_property('Pmin=? [F "goal"]'), object(), 0.52, bounds=Bounds(0.51, 0.53))
        assert (maximizing.guaranteed_value, maximizing.optimistic_value) == (0.51, 0.53)
        assert (minimizing.guaranteed_value, minimizing.optimistic_value) == (0.53, 0.51)

    def test_an_improvement_is_certified_beyond_the_width_of_converged_bounds(self):
        prop = _property('Pmax=? [F "goal"]')
        prop.update_optimum(0.5)
        # the margin is 2 * 1e-4: a design whose bounds are within it of the optimum does not improve on it, one above it does
        within = paynt.specification.property_result.PropertyResult(prop, object(), 0.50015, bounds=Bounds(0.5001, 0.5002))
        above = paynt.specification.property_result.PropertyResult(prop, object(), 0.5004, bounds=Bounds(0.5003, 0.5005))
        straddling = paynt.specification.property_result.PropertyResult(prop, object(), 0.5003, bounds=Bounds(0.5001, 0.5005))
        assert (within.improves_optimum, above.improves_optimum, straddling.improves_optimum) == (False, True, None)
