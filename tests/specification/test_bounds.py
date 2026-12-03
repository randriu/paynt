import operator

import pytest

from paynt.specification.bounds import Bounds, Uncertainty


def at_least(threshold):
    return lambda value: operator.ge(value, threshold)


def at_most(threshold):
    return lambda value: operator.le(value, threshold)


class TestCertify:
    @pytest.mark.parametrize(
        "bounds, decision, certified",
        [
            (Bounds(0.6, 0.7), True, True),
            (Bounds(0.4, 0.7), True, False),
            (Bounds(0.3, 0.4), False, True),
            (Bounds(0.3, 0.6), False, False),
            # a capped check: a lower bound only
            (Bounds(0.6, None), True, True),
            (Bounds(0.3, None), False, False),
        ],
    )
    def test_at_least_needs_the_lower_bound_to_satisfy_and_the_upper_to_violate(self, bounds, decision, certified):
        assert bounds.certify(decision, at_least(0.5), increasing=True) is certified

    @pytest.mark.parametrize(
        "bounds, decision, certified",
        [
            (Bounds(0.3, 0.4), True, True),
            (Bounds(0.3, 0.6), True, False),
            (Bounds(0.6, 0.7), False, True),
            (Bounds(0.6, None), False, True),
            (Bounds(0.3, None), True, False),
        ],
    )
    def test_at_most_needs_the_upper_bound_to_satisfy_and_the_lower_to_violate(self, bounds, decision, certified):
        assert bounds.certify(decision, at_most(0.5), increasing=False) is certified

    def test_no_bounds_certify_nothing(self):
        assert not Bounds().certify(True, at_least(0.5), increasing=True)
        assert not Bounds().certify(False, at_least(0.5), increasing=True)

    def test_an_exact_value_on_the_threshold_is_certified(self):
        assert Bounds(0.5, 0.5).certify(True, at_least(0.5), increasing=True)
        assert Bounds(0.5, 0.5).certify(False, lambda value: value > 0.5, increasing=True)


class TestUncertainty:
    def test_bounds_a_converged_solver_leaves_are_within_precision(self):
        assert Bounds(0.49995, 0.50005).uncertainty(1e-4) is Uncertainty.PRECISION

    def test_precision_is_relative_for_large_values(self):
        assert Bounds(1000.0, 1000.15).uncertainty(1e-4) is Uncertainty.PRECISION
        assert Bounds(1000.0, 1000.5).uncertainty(1e-4) is Uncertainty.NO_BOUNDS

    def test_a_check_stopped_by_the_cap(self):
        assert Bounds(0.3, None, stopped_by_cap=True).uncertainty(1e-4) is Uncertainty.CAP

    def test_trivial_bounds_are_no_bounds(self):
        assert Bounds(0.0, 1.0).uncertainty(1e-4) is Uncertainty.NO_BOUNDS
        assert Bounds(0.0, None).uncertainty(1e-4) is Uncertainty.NO_BOUNDS
