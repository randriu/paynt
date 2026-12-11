import math

import stormpy

from paynt.utils.numbers import Infinity, exact_value


def test_infinity_compares_with_a_rational():
    large = stormpy.Rational(10**30)
    assert large < Infinity() and Infinity() > large
    assert large > Infinity(negative=True) and Infinity(negative=True) < large
    assert large != Infinity()
    assert min(large, Infinity()) == large


def test_infinity_is_still_the_float():
    assert Infinity() == math.inf and Infinity(negative=True) == -math.inf
    assert Infinity() > 1e300


def test_an_infinite_exact_value_becomes_an_infinity():
    assert isinstance(exact_value(math.inf), Infinity)
    assert exact_value(stormpy.Rational(3)) == stormpy.Rational(3)
