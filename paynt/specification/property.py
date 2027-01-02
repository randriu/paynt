from __future__ import annotations

from typing import Any

import stormpy
import payntbind

import paynt.specification.bounds
import paynt.utils.error_handling
import paynt.utils.numbers
import copy
import fractions
import math
import operator

import logging

logger = logging.getLogger(__name__)


def construct_property(prop: Any, relative_error: float, use_exact: bool = False) -> Property:
    rf = prop.get_raw_formula()
    paynt.utils.error_handling.require_conditional_reachability(rf)
    player_index = None
    if not (rf.is_reward_operator_formula or rf.is_probability_operator_formula) and getattr(rf, "is_game_formula", False):
        if use_exact:
            raise paynt.utils.error_handling.InvalidInputError("exact synthesis (--exact) is not supported for game properties")

        player_index = extract_player_index(rf)
        rf = rf.subformula
        prop = stormpy.logic.Property("", rf, set())
    paynt.utils.error_handling.require_constraint_or_objective(rf)
    if rf.has_bound:
        prop = Property(prop, use_exact)
    else:
        prop = OptimalityProperty(prop, relative_error, use_exact)

    if player_index is not None:
        prop.game_optimizing_player = player_index
        # without the bound of a constraint, whose value is compared to the threshold as on an MDP
        prop.game_formula = stormpy.parse_properties(f"<<{player_index}>> {prop.formula}")[0].get_raw_formula()
        prop.game_formula_alt = stormpy.parse_properties(f"<<{player_index}>> {prop.formula_alt}")[0].get_raw_formula()

    return prop


def extract_player_index(formula: Any) -> int:
    # TODO add support for multiple players in coalition
    string = formula.__str__()
    l_idx = string.index("<<")
    r_idx = string.index(">>")
    player_num = string[l_idx + len("<<") : r_idx]
    return int(player_num)


def construct_reward_property(reward_name: str, minimizing: bool, target_label: str) -> OptimalityProperty:
    direction = "min" if minimizing else "max"
    formula_str = 'R{"' + reward_name + '"}' + f'{direction}=? [F "{target_label}"]'
    formula = stormpy.parse_properties(formula_str)[0]
    return OptimalityProperty(formula, 0)


def construct_discounted_reward_property(reward_name: str, minimizing: bool, discount_factor: float, relative_error: float = 0) -> OptimalityProperty:
    direction = "min" if minimizing else "max"
    formula_str = 'R{"' + reward_name + '"}' + f"{direction}=? [Cdiscount={discount_factor}]"
    formula = stormpy.parse_properties(formula_str)[0]
    return OptimalityProperty(formula, relative_error)


def construct_specification(stormpy_properties: list[Any], relative_error: float = 0, use_exact: bool = False) -> Specification:
    """The canonical way to build a Specification from a list of raw stormpy properties."""
    Property.initialize(use_exact)
    properties = [construct_property(p, relative_error, use_exact) for p in stormpy_properties]
    return Specification(properties)


#: --conditional-algorithm: Storm's algorithms for conditional properties that give a scheduler (policy iteration gives none)
CONDITIONAL_ALGORITHMS = {
    "default": stormpy.environments.ConditionalAlgorithmSetting.DEFAULT,
    "restart": stormpy.environments.ConditionalAlgorithmSetting.RESTART,
    "bisection": stormpy.environments.ConditionalAlgorithmSetting.BISECTION,
    "bisection-advanced": stormpy.environments.ConditionalAlgorithmSetting.BISECTION_ADVANCED,
    "bisection-pt": stormpy.environments.ConditionalAlgorithmSetting.BISECTION_PT,
    "bisection-advanced-pt": stormpy.environments.ConditionalAlgorithmSetting.BISECTION_ADVANCED_PT,
}


class Property:
    """Wrapper over a stormpy property."""

    # model checking environment (method & precision)
    environment: stormpy.Environment | None = None
    # environment of compute_expected_visits: Topological even with --sound, as the visits only steer splitting and need no soundness
    environment_expected_visits: stormpy.Environment | None = None
    # --precision: model checking precision for MDPs (and conditional properties)
    model_checking_precision: float = 1e-4
    # --dtmc-precision: model checking precision for Markov chains, Storm's default
    dtmc_precision: float = 1e-6
    # cap on minmax (value-iteration-family) solver iterations: without one, a non-converging direction (e.g. a reward property that never stabilizes) can hang
    # indefinitely, which matters most for SMPMC, as it model-checks once per relevant theory-solver decision. A check stopped by it is detected (see
    # read_bounds).
    max_minmax_iterations: int = 10000
    # --sound: decide by the verdicts Storm's bounds certify only (see paynt.specification.bounds); a verdict they leave open is undecided
    sound: bool = False
    # --certify (implies --sound): the bounds of every check are those of a Storm certificate checked against the model (see model_check)
    certify: bool = False
    # whether an expected reward of the loaded sketch has a negative reward (see use_solvers_for_negative_rewards)
    negative_rewards: bool = False
    # Storm's method for certificates: interval iteration that rounds each bound in its sound direction
    certificate_method: str = "fp-roundii"
    # --conditional-algorithm: Storm's algorithm for conditional properties (see CONDITIONAL_ALGORITHMS)
    conditional_algorithm: str = "default"

    @classmethod
    def set_model_checking_precision(cls, precision: float) -> None:
        cls.model_checking_precision = precision
        assert cls.environment is not None, "Property.initialize must be called before setting precision"
        cls.environment.solver().min_max().precision = stormpy.Rational(precision)
        conditional = cls.environment.modelchecker().conditional()
        conditional.precision = stormpy.Rational(precision)
        conditional.relative_precision = False

    @classmethod
    def set_dtmc_precision(cls, precision: float) -> None:
        """The precision of the linear equation solvers, which solve Markov chains."""
        cls.dtmc_precision = precision
        assert cls.environment is not None and cls.environment_expected_visits is not None, "Property.initialize must be called before setting precision"
        payntbind.synthesis.set_linear_equation_solver_precision(cls.environment.solver(), stormpy.Rational(precision))
        payntbind.synthesis.set_linear_equation_solver_precision(cls.environment_expected_visits.solver(), stormpy.Rational(precision))

    @classmethod
    def initialize(cls, use_exact: bool = False) -> None:
        cls.negative_rewards = False
        cls.environment = stormpy.Environment()
        cls.environment_expected_visits = stormpy.Environment()
        cls.environment_expected_visits.solver().set_linear_equation_solver_type(stormpy.environments.EquationSolverType.TOPOLOGICAL)
        cls.set_model_checking_precision(cls.model_checking_precision)
        cls.set_dtmc_precision(cls.dtmc_precision)
        cls.environment.solver().min_max().maximal_number_of_iterations = cls.max_minmax_iterations

        se = cls.environment.solver()
        if cls.sound and not use_exact:
            # Storm picks methods that give bounds; Markov chains are solved directly (SparseLU), as the sound iterative methods do not converge on chains
            # with a huge expected reward
            se.force_soundness = True
            se.set_linear_equation_solver_type(stormpy.environments.EquationSolverType.EIGEN)
        else:
            se.set_linear_equation_solver_type(stormpy.environments.EquationSolverType.TOPOLOGICAL)

        if use_exact:
            se.min_max().method = stormpy.environments.MinMaxMethod.POLICY_ITERATION
        else:
            se.min_max().method = stormpy.environments.MinMaxMethod.OPTIMISTIC_VALUE_ITERATION

        cls.environment.modelchecker().conditional().algorithm = CONDITIONAL_ALGORITHMS[cls.sound_conditional_algorithm()]
        payntbind.synthesis.set_certificate_method(cls.environment, cls.certificate_method)
        if use_exact:
            # Storm computes a conditional value exactly only with precision 0, its default in exact arithmetic (set_model_checking_precision overrides it)
            cls.environment.modelchecker().conditional().precision = stormpy.Rational(0)

    @classmethod
    def settings(cls) -> dict[str, Any]:
        """How the models of the sketch loaded last are checked, for use_settings: loading another one changes it."""
        names = [
            "environment",
            "environment_expected_visits",
            "model_checking_precision",
            "dtmc_precision",
            "sound",
            "certify",
            "negative_rewards",
            "conditional_algorithm",
        ]
        return {name: getattr(cls, name) for name in names}

    @classmethod
    def use_settings(cls, settings: dict[str, Any]) -> None:
        for name, value in settings.items():
            setattr(cls, name, value)

    @classmethod
    def use_solvers_for_negative_rewards(cls, solver: Any) -> None:
        """Set the methods of solver, a Storm solver environment, that work with negative rewards.

        Storm takes 0 for a lower bound on every expected reward. With negative rewards it is none: optimistic value iteration stops too early, and gmm++ rounds
        negative values up to 0. Value iteration (or policy iteration) and state elimination do not use the bound.
        """
        if solver.min_max().method == stormpy.environments.MinMaxMethod.OPTIMISTIC_VALUE_ITERATION:
            solver.min_max().method = stormpy.environments.MinMaxMethod.VALUE_ITERATION
        solver.set_linear_equation_solver_type(stormpy.environments.EquationSolverType.ELIMINATION)

    @classmethod
    def set_negative_rewards(cls, use_exact: bool = False) -> None:
        """Note that the loaded sketch has negative rewards, and solve it accordingly."""
        assert cls.environment is not None, "Property.initialize must be called before setting negative rewards"
        cls.negative_rewards = True
        if not use_exact:
            cls.use_solvers_for_negative_rewards(cls.environment.solver())

    @classmethod
    def model_check(cls, model: Any, formula: Any, only_initial_states: bool = False, capped: bool = True) -> Any:
        """:param capped: whether min-max solvers stop after max_minmax_iterations (unless --sound), which leaves a wrong value if they do"""
        assert cls.environment is not None, "Property.initialize must be called before model checking"
        min_max = cls.environment.solver().min_max()
        cap = min_max.maximal_number_of_iterations
        if not capped:
            min_max.maximal_number_of_iterations = 2**64 - 1
        try:
            # a POMDP is checked as its underlying MDP (stormpy refuses partially observable models unless asked to)
            return stormpy.model_checking(
                model, formula, only_initial_states=only_initial_states, extract_scheduler=True, force_fully_observable=True, environment=cls.environment
            )
        finally:
            min_max.maximal_number_of_iterations = cap

    @classmethod
    def certify_result(cls, model: Any, formula: Any, result: Any) -> bool:
        """--certify: replace the bounds of result, model_check(model, formula), by those of a Storm certificate checked against the model, or drop them if it
        is invalid (see payntbind's certifyResult).

        :return: whether the certificate is valid
        """
        assert cls.environment is not None, "Property.initialize must be called before model checking"
        return payntbind.synthesis.certify_result(cls.environment, model, formula, result)

    @classmethod
    def read_bounds(cls, model: Any, result: Any, state: int, capped: bool = True) -> paynt.specification.bounds.Bounds:
        """Storm's bounds on the value of state in result, which model_check(model, ..., capped=capped) gave.

        Optimistic value iteration gives a lower bound always and an upper bound once it has converged, so its result for an MDP with no upper bound stopped at
        the iteration cap.
        """
        assert cls.environment is not None, "Property.initialize must be called before model checking"
        if cls.negative_rewards:
            # they rest on 0 as a lower bound
            return paynt.specification.bounds.Bounds()
        min_max = cls.environment.solver().min_max()
        stopped_by_cap = (
            capped
            and min_max.maximal_number_of_iterations < 2**64 - 1
            and min_max.method == stormpy.environments.MinMaxMethod.OPTIMISTIC_VALUE_ITERATION
            and model.is_nondeterministic_model
            and result.has_lower_bounds()
            and not result.has_upper_bounds()
        )
        return paynt.specification.bounds.Bounds.read(result, state, stopped_by_cap)

    @classmethod
    def compute_expected_visits(cls, model: Any) -> list[float]:
        result = stormpy.analysis.compute_expected_number_of_visits(model, environment=cls.environment_expected_visits)
        return list(result.get_value_vector())

    @classmethod
    def sound_conditional_algorithm(cls) -> str:
        """The conditional algorithm to use: in sound mode, restart rather than Storm's default bisection, which Storm does not consider sound."""
        if cls.sound and cls.conditional_algorithm == "default":
            return "restart"
        return cls.conditional_algorithm

    @staticmethod
    def above_model_checking_precision(a: Any, b: Any) -> bool:
        """Whether a and b differ by more than model checking tells apart: the precision, or in sound mode the width of the bounds of a converged check (twice
        the precision, relative to a large value), so that the bounds can show it."""
        if isinstance(a, stormpy.Rational) or isinstance(b, stormpy.Rational):
            # exact mode: every difference counts
            return True
        if not Property.sound:
            return abs(a - b) > Property.model_checking_precision
        if math.isinf(b):
            return a != b
        return abs(a - b) > 2 * Property.model_checking_precision * max(1.0, abs(b))

    def __init__(self, prop: Any, use_exact: bool = False):
        self.property = prop
        rf = prop.get_raw_formula()

        self.game_optimizing_player: int | None = None  # player index for game properties
        self.game_formula: Any = None
        # set alongside game_formula by construct_property, for game properties only -- declared here (not
        # just assigned dynamically there) so it has the same documented default as game_formula itself
        self.game_formula_alt: Any = None

        self.use_exact = use_exact
        # see discount_correction_factor; set only by paynt.parser.sketch's Cassandra branch
        self.discount_factor_correction: float | None = None

        # use comparison type to deduce optimizing direction
        comparison_type = rf.comparison_type
        self.minimizing = comparison_type in [stormpy.logic.ComparisonType.LESS, stormpy.logic.ComparisonType.LEQ]
        self.op = {
            stormpy.logic.ComparisonType.LESS: operator.lt,
            stormpy.logic.ComparisonType.LEQ: operator.le,
            stormpy.logic.ComparisonType.GREATER: operator.gt,
            stormpy.logic.ComparisonType.GEQ: operator.ge,
        }[comparison_type]

        # set threshold
        if use_exact:
            self.threshold = rf.threshold_expr.evaluate_as_rational()
            self.threshold_plus_precision = self.threshold
        else:
            # Storm's evaluate_as_double rounds toward zero (0.2 becomes 0.19999999999999998), Python rounds a fraction to the nearest double
            self.threshold = float(fractions.Fraction(str(rf.threshold_expr.evaluate_as_rational())))
            if self.minimizing:
                self.threshold_plus_precision = self.threshold + Property.model_checking_precision
            else:
                self.threshold_plus_precision = self.threshold - Property.model_checking_precision

        # construct quantitative formula (without bound) for explicit model checking
        # set optimality type
        self.formula = rf.clone()
        self.formula.remove_bound()
        if self.minimizing:
            self.formula.set_optimality_type(stormpy.logic.OptimizationDirection.MINIMIZE)
        else:
            self.formula.set_optimality_type(stormpy.logic.OptimizationDirection.MAXIMIZE)
        self.formula_alt = Property.alt_formula(self.formula)
        # with the bound kept, Storm decides the threshold and may skip computing the value (it does for a conditional property, see
        # paynt.utils.conditional.model_check)
        self.formula_with_bound = rf.clone()
        self.formula_with_bound.set_optimality_type(self.formula.optimality_type)
        self.formula_with_bound_alt = Property.alt_formula(self.formula_with_bound)

    @staticmethod
    def alt_formula(formula: Any) -> Any:
        """:return: formula with the opposite optimality type."""
        formula_alt = formula.clone()
        optimality_type = formula.optimality_type
        if optimality_type == stormpy.logic.OptimizationDirection.MINIMIZE:
            optimality_type = stormpy.logic.OptimizationDirection.MAXIMIZE
        else:
            optimality_type = stormpy.logic.OptimizationDirection.MINIMIZE
        formula_alt.set_optimality_type(optimality_type)
        return formula_alt

    def __str__(self) -> str:
        return str(self.property.get_raw_formula())

    @property
    def reward(self) -> bool:
        return self.formula.is_reward_operator_formula

    @property
    def is_discounted_reward(self) -> bool:
        return self.formula.is_reward_operator_formula and self.formula.subformula.is_discounted_total_reward_formula

    def extract_discount_factor_from_formula(self) -> float:
        assert self.is_discounted_reward
        return self.formula.subformula.discount_factor_double

    @property
    def discount_correction_factor(self) -> float:
        """Cassandra-derived models add a synthetic, zero-reward initial state (see DecPomdp.cpp), so Cdiscount double-counts one discount step through it;
        discount_factor_correction (set only by paynt.parser.sketch's Cassandra branch) holds the value to divide back out.

        None means "no correction needed", not "unknown" -- a property can be discounted without this ever applying as this only applies for cases where the
        model comes from a Cassandra format.
        """
        if self.discount_factor_correction is None:
            return 1.0
        return 1.0 / self.discount_factor_correction

    @property
    def maximizing(self) -> bool:
        return not self.minimizing

    @property
    def is_until(self) -> bool:
        return self.formula.subformula.is_until_formula

    @property
    def is_conditional(self) -> bool:
        """Whether this is a conditional reachability property P[F target || F condition], see paynt.utils.conditional."""
        return isinstance(self.formula.subformula, stormpy.logic.ConditionalFormula)

    @property
    def is_step_bounded(self) -> bool:
        """Whether the property looks a bounded number of steps ahead: a step-bounded until or eventually (F<=k, U<=k, F[a,b]), next (X), or a cumulative (C<=k)
        or instantaneous (I=k) reward.

        Storm gives no scheduler for such a property on an MDP: the best policy depends on the step.
        """
        path_formula = self.formula.subformula
        bounded_kinds = (
            stormpy.logic.BoundedUntilFormula,
            stormpy.logic.CumulativeRewardFormula,
            stormpy.logic.DiscountedCumulativeRewardFormula,
            stormpy.logic.InstantaneousRewardFormula,
        )
        # stormpy has no class for a next formula, which Storm prints as "X <formula>"
        return isinstance(path_formula, bounded_kinds) or str(path_formula).startswith("X ")

    @property
    def has_game_formula(self) -> bool:
        return self.game_formula is not None

    def transform_until_to_eventually(self, model: Any) -> None:
        """Check an until formula `phi1 U phi2` as `F phi2` if the model gives both the same paths (see ModelIndex.until_is_eventually): more of PAYNT supports
        a target to reach.

        Otherwise the until formula stays, which only model checking supports.
        """
        if not self._until_is_eventually(model):
            return
        formula = payntbind.synthesis.transform_until_to_eventually(self.property.get_raw_formula())
        prop = stormpy.logic.Property("", formula, set())
        self.__init__(prop, self.use_exact)  # type: ignore[misc]

    def _until_is_eventually(self, model: Any) -> bool:
        # local: paynt.model.model imports this module
        from paynt.model.model import ModelIndex

        if not self.is_until:
            return False
        if not ModelIndex.until_is_eventually(model, self.formula.subformula):
            logger.info(f"checking {self} as it is: a state where neither side holds can reach the right side")
            return False
        logger.info(f"checking {self} as reaching its right side: no state where neither side holds can")
        return True

    def property_copy(self) -> Any:
        return stormpy.logic.Property("", self.property.get_raw_formula().clone(), set())

    def copy(self) -> Property:
        new_property = Property(self.property_copy(), self.use_exact)
        new_property.discount_factor_correction = self.discount_factor_correction
        return new_property

    def result_valid(self, value: Any) -> bool:
        """Whether the value of a single design is valid: an infinite reward means the design does not surely reach the target, and None (the value of a
        conditional property is undefined) that it does not reach the condition."""
        return value is not None and (not self.reward or value != math.inf)

    def best_case_is_unknown(self, value: Any) -> bool:
        """Whether value, the best case of this property over several designs, says nothing about them.

        The best case of a maximizing reward is a maximum, which is infinite as soon as one scheduler of the MDP fails to surely reach the target, even if every
        design reaches it. A minimum is infinite only if every design is: that best case is a valid verdict.
        """
        return self.reward and self.maximizing and value == math.inf

    def satisfies_threshold(self, value: Any) -> bool:
        return self.result_valid(value) and self.compare_to_threshold(value)

    def compare_to_threshold(self, value: Any) -> bool:
        """The comparison satisfies_threshold makes of a valid value: it holds for every value above one for which it holds if the property maximizes, else for
        every value below."""
        return self.op(value, self.threshold)

    def satisfies_threshold_within_precision(self, value: Any) -> bool:
        return self.result_valid(value) and self.op(value, self.threshold_plus_precision)

    @property
    def can_be_improved(self) -> bool:
        return False

    def negate(self) -> Property:
        negated_formula = self.property.get_raw_formula().clone()
        negated_formula.comparison_type = {
            stormpy.logic.ComparisonType.LESS: stormpy.logic.ComparisonType.GEQ,
            stormpy.logic.ComparisonType.LEQ: stormpy.logic.ComparisonType.GREATER,
            stormpy.logic.ComparisonType.GREATER: stormpy.logic.ComparisonType.LEQ,
            stormpy.logic.ComparisonType.GEQ: stormpy.logic.ComparisonType.LESS,
        }[negated_formula.comparison_type]
        stormpy_property_negated = stormpy.logic.Property("", negated_formula, set())
        negated_property = Property(stormpy_property_negated, self.use_exact)
        negated_property.discount_factor_correction = self.discount_factor_correction
        return negated_property

    def get_target_label(self) -> str:
        paynt.utils.error_handling.require_eventually(self)
        target = self.formula.subformula.subformula
        if isinstance(target, stormpy.logic.AtomicLabelFormula):
            target_label = target.label
        elif isinstance(target, stormpy.logic.AtomicExpressionFormula):
            target_label = str(target)
        else:
            raise paynt.utils.error_handling.InvalidInputError(f"unknown type of target expression {str(target)}, expected atomic label or atomic expression")
        return target_label

    def get_reward_name(self) -> str:
        assert self.reward
        return self.formula.reward_name

    def transform_to_optimality_formula(self, prism: Any) -> Any:
        direction = "min" if self.minimizing else "max"
        if self.reward:
            if isinstance(self.formula.subformula.subformula, stormpy.logic.AtomicLabelFormula):
                formula_str = f'R{{"{self.get_reward_name()}"}}{direction}=? [F "{self.get_target_label()}"]'
            else:
                formula_str = f'R{{"{self.get_reward_name()}"}}{direction}=? [F {self.get_target_label()}]'
        else:
            if isinstance(self.formula.subformula.subformula, stormpy.logic.AtomicLabelFormula):
                formula_str = f'P{direction}=? [F "{self.get_target_label()}"]'
            else:
                formula_str = f"P{direction}=? [F {self.get_target_label()}]"
        return stormpy.parse_properties(formula_str, prism)[0]


class OptimalityProperty(Property):
    """Optimality property can remember current optimal value and adapt the corresponding threshold wrt epsilon."""

    def __init__(self, prop: Any, epsilon: float = 0, use_exact: bool = False):
        self.property = prop
        rf = prop.get_raw_formula()

        self.game_optimizing_player: int | None = None  # player index for game properties
        self.game_formula: Any = None
        # set alongside game_formula by construct_property, for game properties only -- declared here (not
        # just assigned dynamically there) so it has the same documented default as game_formula itself
        self.game_formula_alt: Any = None

        self.use_exact = use_exact
        # see Property.discount_correction_factor; set only by paynt.parser.sketch's Cassandra branch
        self.discount_factor_correction: float | None = None

        # use comparison type to deduce optimizing direction
        if rf.optimality_type == stormpy.logic.OptimizationDirection.MINIMIZE:
            self.minimizing = True
            self.op = operator.lt
        else:
            self.minimizing = False
            self.op = operator.gt

        # construct quantitative formula (without bound) for explicit model checking
        self.formula = rf.clone()
        self.formula_alt = Property.alt_formula(self.formula)

        # additional optimality stuff
        self.optimum = None
        if use_exact:
            self.epsilon = stormpy.Rational(epsilon)
        else:
            self.epsilon = epsilon

        self.reset()

    def __str__(self) -> str:
        eps = f" [eps = {self.epsilon}]" if self.epsilon > 0 else ""
        return f"{str(self.formula)}{eps}"

    def copy(self) -> OptimalityProperty:
        new_property = OptimalityProperty(self.property_copy(), self.epsilon, self.use_exact)
        new_property.discount_factor_correction = self.discount_factor_correction
        return new_property

    def reset(self) -> None:
        self.optimum = None
        if self.use_exact:
            self.threshold = paynt.utils.numbers.Infinity(negative=self.maximizing)
        else:
            self.threshold = math.inf if self.minimizing else -math.inf

    def meets_op(self, a: Any, b: Any) -> bool:
        """For optimality objective, we want to accept improvements above model checking precision."""
        return b is None or (Property.above_model_checking_precision(a, b) and self.op(a, b))

    def satisfies_threshold(self, value: Any) -> bool:
        return self.result_valid(value) and self.compare_to_threshold(value)

    def compare_to_threshold(self, value: Any) -> bool:
        return self.meets_op(value, self.threshold)

    def improves_optimum(self, value: Any) -> bool:
        return self.result_valid(value) and self.compare_to_optimum(value)

    def compare_to_optimum(self, value: Any) -> bool:
        """The comparison improves_optimum makes of a valid value, monotone like compare_to_threshold."""
        return self.meets_op(value, self.optimum)

    def update_optimum(self, optimum: Any) -> None:
        self.optimum = optimum
        # relative to the optimum's magnitude, so that a negative optimum moves the threshold to the harder side too
        if self.minimizing:
            self.threshold = optimum - self.epsilon * abs(optimum)
        else:
            self.threshold = optimum + self.epsilon * abs(optimum)

    def suboptimal_value(self) -> Any:
        assert self.optimum is not None
        if self.minimizing:
            return self.optimum * (1 + self.model_checking_precision)
        return self.optimum * (1 - self.model_checking_precision)

    def transform_until_to_eventually(self, model: Any) -> None:
        if not self._until_is_eventually(model):
            return
        formula = payntbind.synthesis.transform_until_to_eventually(self.property.get_raw_formula())
        prop = stormpy.logic.Property("", formula, set())
        self.__init__(prop, self.epsilon, self.use_exact)  # type: ignore[misc]

    @property
    def can_be_improved(self) -> bool:
        return not (not self.reward and self.minimizing and self.threshold == 0)

    def negate(self) -> OptimalityProperty:
        negated_formula = self.property.get_raw_formula().clone()
        negate_optimality_type = {
            stormpy.logic.OptimizationDirection.MINIMIZE: stormpy.logic.OptimizationDirection.MAXIMIZE,
            stormpy.logic.OptimizationDirection.MAXIMIZE: stormpy.logic.OptimizationDirection.MINIMIZE,
        }[negated_formula.optimality_type]
        negated_formula.set_optimality_type(negate_optimality_type)
        stormpy_property_negated = stormpy.logic.Property("", negated_formula, set())
        negated_property = OptimalityProperty(stormpy_property_negated, self.epsilon, self.use_exact)
        negated_property.discount_factor_correction = self.discount_factor_correction
        return negated_property


class Specification:
    def __init__(self, properties: list[Property]):
        self.constraints: list[Property] = []
        self.optimality: OptimalityProperty | None = None

        # sort the properties
        optimalities = []
        for p in properties:
            if type(p) is Property:
                self.constraints.append(p)
            if type(p) is OptimalityProperty:
                optimalities.append(p)
        assert len(optimalities) <= 1, "multiple optimality objectives were specified"
        if optimalities:
            self.optimality = optimalities[0]

    def __str__(self) -> str:
        s = ""
        if self.constraints:
            s += "constraints: " + ",".join([str(c) for c in self.constraints]) + "; "
        if self.optimality is not None:
            s += "optimality: " + str(self.optimality)
        return s

    def copy(self) -> Specification:
        properties = [p.copy() for p in self.all_properties()]
        return Specification(properties)

    def copy_for_run(self) -> Specification:
        """A copy whose properties are copies of these with everything kept, unlike copy(): a run updates it instead of this one (see
        SynthesisTask.specification_copy)."""
        return Specification([copy.copy(p) for p in self.all_properties()])

    def reset(self) -> None:
        if self.optimality is not None:
            self.optimality.reset()

    @property
    def has_optimality(self) -> bool:
        return self.optimality is not None

    @property
    def num_properties(self) -> int:
        return len(self.constraints) + (1 if self.has_optimality else 0)

    @property
    def is_single_property(self) -> bool:
        return self.num_properties == 1

    def all_properties(self) -> list[Property]:
        properties = list(self.constraints)
        if self.optimality is not None:
            properties += [self.optimality]
        return properties

    def all_constraint_indices(self) -> range:
        return range(len(self.constraints))

    def stormpy_properties(self) -> list[Any]:
        return [p.property for p in self.all_properties()]

    def stormpy_formulae(self) -> list[Any]:
        return [p.formula for p in self.all_properties()]

    def contains_until_properties(self) -> bool:
        return any(p.is_until for p in self.all_properties())

    def transform_until_to_eventually(self, model: Any) -> None:
        for p in self.all_properties():
            p.transform_until_to_eventually(model)

    def check(self) -> None:
        # TODO
        pass

    def can_be_improved(self) -> bool:
        return any(prop.can_be_improved for prop in self.all_properties())

    def properties_with_negative_rewards(self, model: Any) -> list[Property]:
        """The expected rewards whose reward model in model has a negative reward."""
        negative = []
        for prop in self.all_properties():
            if not prop.reward:
                continue
            # an unnamed reward operator refers to the only reward model
            names = [prop.formula.reward_name] if prop.formula.has_reward_model_name() else list(model.reward_models.keys())
            for reward_model in (model.reward_models[name] for name in names):
                vectors = [reward_model.state_rewards] if reward_model.has_state_rewards else []
                vectors += [reward_model.state_action_rewards] if reward_model.has_state_action_rewards else []
                if any(reward < 0 for vector in vectors for reward in vector):
                    negative.append(prop)
                    break
        return negative

    @property
    def contains_maximizing_reward_properties(self) -> bool:
        return any(c.reward and not c.minimizing for c in self.all_properties())

    def negate(self) -> Specification:
        properties_negated = [p.negate() for p in self.all_properties()]
        return Specification(properties_negated)

    def rewrap(self, new_properties: list[Any], use_exact: bool = False) -> Specification:
        """Rebuild a Specification from new raw stormpy properties (e.g. after PRISM->JANI translation changed their atoms), preserving each property's paynt-
        level type (Property vs OptimalityProperty) and epsilon.

        :param new_properties: raw stormpy properties, same order and length as self.all_properties()
        """
        old_properties = self.all_properties()
        assert len(new_properties) == len(old_properties)
        properties_rewrapped = []
        for prop_old, prop_new in zip(old_properties, new_properties, strict=False):
            if type(prop_old) is Property:
                p = Property(prop_new, use_exact)
            else:
                assert isinstance(prop_old, OptimalityProperty)
                p = OptimalityProperty(prop_new, prop_old.epsilon, use_exact)
            properties_rewrapped.append(p)
        return Specification(properties_rewrapped)
