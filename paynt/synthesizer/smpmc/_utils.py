from __future__ import annotations

from typing import Any

import stormpy

import paynt.colored_mdp
import paynt.parameter_space.parameter_space
import paynt.specification.property
import paynt.synthesizer.forall
import paynt.synthesizer.synthesizer_ar
import paynt.task

import logging

logger = logging.getLogger(__name__)


def verify_robust(
    colored_mdp: paynt.colored_mdp.ColoredMdp,
    task: paynt.task.SynthesisTask,
    robust_assignment: paynt.parameter_space.parameter_space.ParameterSpace,
    value: Any = None,
) -> bool:
    """Check a robust result independently of Z3, as molehill's tests/test_robust.py does: robust_assignment is robust iff AR finds none of its members to
    satisfy the negated specification, and none of them gets stuck in a state without a choice (AR skips such a member).

    :param value: for an optimality objective, the claimed worst case over robust_assignment, checked as the threshold "at least as good as value"
    """
    # a search for members that violate it, over every parameter
    colored_mdp = paynt.synthesizer.forall.without_forall(colored_mdp)
    stuck = colored_mdp.find_deadlocked_design(robust_assignment)
    if stuck is not None:
        logger.error(f"robustness check failed, this member reaches a state without a choice: {stuck}")
        return False
    specification = task.specification
    if specification.optimality is not None:
        assert value is not None, "verifying a robust optimum needs its value"
        specification = _threshold_specification(specification.optimality, value)
    negated_task = paynt.task.SynthesisTask.from_specification(specification.negate(), use_exact=task.use_exact)
    synthesizer = paynt.synthesizer.synthesizer_ar.SynthesizerAR(colored_mdp, negated_task)
    counterexample = synthesizer.synthesize(robust_assignment, print_stats=False)
    if counterexample is not None:
        logger.error(f"robustness check failed, this member violates the specification: {counterexample}")
    return counterexample is None


def _threshold_specification(optimality: paynt.specification.property.OptimalityProperty, value: Any) -> paynt.specification.property.Specification:
    """The objective as a threshold: at least as good as value, relaxed by the model checking precision (value itself is only that precise)."""
    formula = optimality.property.get_raw_formula().clone()
    bound = value
    if not optimality.use_exact:
        tolerance = paynt.specification.property.Property.model_checking_precision * max(1, abs(value))
        bound = value + tolerance if optimality.minimizing else value - tolerance
    comparison = stormpy.logic.ComparisonType.LEQ if optimality.minimizing else stormpy.logic.ComparisonType.GEQ
    # not stormpy.Rational(bound) for an exact bound, which rounds it to a float
    threshold = bound if isinstance(bound, stormpy.Rational) else stormpy.Rational(bound)
    formula.set_bound(comparison, stormpy.expressions.ExpressionManager().rational(threshold))
    formula.remove_optimality_type()
    prop = paynt.specification.property.Property(stormpy.logic.Property("", formula, set()), optimality.use_exact)
    prop.discount_factor_correction = optimality.discount_factor_correction
    return paynt.specification.property.Specification([prop])


def worst_case_by_ar(
    colored_mdp: paynt.colored_mdp.ColoredMdp,
    optimality: paynt.specification.property.OptimalityProperty,
    robust_assignment: paynt.parameter_space.parameter_space.ParameterSpace,
) -> Any:
    """The worst case of the objective over robust_assignment's members, by AR on the opposite objective -- with relative error 0: stopping early could
    overestimate the worst case."""
    opposite = optimality.negate()
    exact_opposite = paynt.specification.property.OptimalityProperty(opposite.property, 0, optimality.use_exact)
    exact_opposite.discount_factor_correction = opposite.discount_factor_correction
    task = paynt.task.SynthesisTask.from_specification(paynt.specification.property.Specification([exact_opposite]), use_exact=optimality.use_exact)
    synthesizer = paynt.synthesizer.synthesizer_ar.SynthesizerAR(paynt.synthesizer.forall.without_forall(colored_mdp), task)
    synthesizer.synthesize(robust_assignment, keep_optimum=True, print_stats=False)
    return synthesizer.best_assignment_value
