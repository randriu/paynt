"""Algorithm 1 "CheckMDPs" (arXiv:2511.08078): decide whether a `viable(...)`/`not viable(...)` literal over a partial parameter assignment is refuted, by
model-checking the induced sub-MDP with Storm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

import stormpy

import paynt.colored_mdp
import paynt.parameter_space.parameter_space
import paynt.specification.bounds
import paynt.specification.property
import paynt.specification.property_result
import paynt.synthesizer.forall
import paynt.synthesizer.smpmc.cache
import paynt.synthesizer.statistic
import paynt.utils.error_handling

import logging

logger = logging.getLogger(__name__)


@dataclass
class TheoryResult:
    """A refutation: the minimized set of parameters responsible, and the value that triggered it."""

    conflict_parameters: list[int]
    value: Any


@dataclass
class WorstCase:
    """A bound on a policy's worst case over the environments (at least as bad as that worst case, up to model checking precision); exact if some environment
    attains it."""

    value: Any
    exact: bool


class ColoredMdpTheory:
    """Owns the Storm-calling half of the theory solver.

    Stateless across polarities/literals except for the epoch counter (bumped once per optimum update, see the optimality loop in synthesizer.py), the result
    cache and the worst-case bounds -- one instance is shared by every SmpmcPropagator produced via Z3's fresh() during MBQI, so all of them stay consistent
    across quantifier-instantiation sub-contexts.
    """

    def __init__(
        self,
        colored_mdp: paynt.colored_mdp.ColoredMdp,
        prop: paynt.specification.property.Property,
        stat: paynt.synthesizer.statistic.Statistic | None = None,
        forall_parameters: list[int] | None = None,
    ):
        """:param forall_parameters: the universally quantified parameters of a robust search; the remaining ones, the policy, key worst_case_bound()"""
        self.colored_mdp = colored_mdp
        self.prop = prop
        self.stat = stat
        self.cache = paynt.synthesizer.smpmc.cache.PartialModelCache()
        # bumped by the optimality loop (synthesizer.py) each time the threshold tightens, so verdicts cached under a looser threshold are not reused
        self.epoch = 0
        self.mc_calls = 0
        # an error the theory raised inside a Z3 callback, which the propagator cannot raise itself: the synthesizer raises it once check() returns
        self.failure: Exception | None = None
        # whether the time limit is reached, set by the synthesizer: the propagator asks at every callback and interrupts the search once it is (never anywhere
        # else, see SynthesizerSMPMC._limit_solver_time)
        self.time_is_up: Callable[[], bool] = lambda: False

        # Robust search: Z3 only reports a policy once every environment has been covered by refuted `not viable` literals, each of which comes with its
        # model-checked worst case over its region -- so the worst of those, per policy, bounds the policy's worst case over all environments, and beats the
        # current threshold. See worst_case_bound(); reset with every epoch, as the covering is only valid under the threshold it was refuted against.
        self.policy_parameters: list[int] | None = None
        if forall_parameters:
            forall = set(forall_parameters)
            self.policy_parameters = [parameter for parameter in range(colored_mdp.parameter_space.num_parameters) if parameter not in forall]
        self._worst_case: dict[tuple[int, ...], WorstCase] = {}
        # a maximized reward of a robust search: every design must surely reach the target, which its least reward over a region does not show
        self._reaching: paynt.specification.property.Property | None = None
        if forall_parameters and prop.reward and prop.maximizing:
            self._reaching = paynt.synthesizer.forall.reaching_property(prop)
        # policies with a refutation of unknown value: no bound
        self._worst_case_unknown: set[tuple[int, ...]] = set()
        self._worst_case_epoch = 0

        self.first_full_assignment_checked = False

        # the checks that value iteration did not finish within the iteration cap and policy iteration decided (see _model_check)
        self.policy_iteration_checks = 0
        self._policy_iteration_environment: Any = None
        # sound mode: the full assignments whose verdict the bounds leave open, left out undecided (see check)
        self.undecided: dict[tuple[tuple[int, int], ...], paynt.parameter_space.parameter_space.ParameterSpace] = {}

    def check(self, fixed: dict[int, int], polarity: bool) -> TheoryResult | None:
        """:param fixed: {parameter_index: option} for every parameter currently decided in the partial
            model Z3 is exploring.
        :param polarity: True to check the `viable(...)` literal, False for `not viable(...)`.
        :returns: None if inconclusive (this partial assignment could still go either way), else a
            TheoryResult describing the refutation to hand back to Z3 as a learned conflict.
        """
        # The BitVec encoding has spare headroom beyond a parameter's option count (paynt/parameter_space/bitvec.py), so Z3 can transiently fix a variable to a
        # value outside its options. The in_range() constraint rejects such a branch on its own, and building a sub-MDP for it fails in stormpy's submodel
        # construction (deadlock state), so treat it as inconclusive.
        for parameter, option in fixed.items():
            if option not in self.colored_mdp.parameter_space.parameter_options(parameter):
                return None

        cached = self.cache.lookup(fixed, polarity, self.epoch)
        if cached is None:
            return None
        if cached is not paynt.synthesizer.smpmc.cache.MISS:
            refutation = min(cached, key=lambda refutation: len(refutation.conflict_parameters))
            if polarity is False:
                # each cached region contains the query's, so each value bounds it; the tightest does so best
                known = [refutation for refutation in cached if refutation.value is not None]
                exact_refutations = [refutation for refutation in known if refutation.exact]
                if exact_refutations:
                    self._record_worst_case(fixed, exact_refutations[0].value, True)
                elif known:
                    tightest = min if self.prop.minimizing else max
                    self._record_worst_case(fixed, tightest(refutation.value for refutation in known), False)
                else:
                    self._record_worst_case(fixed, None, False)
            return TheoryResult(refutation.conflict_parameters, refutation.value)

        eta = self.colored_mdp.parameter_space.copy()
        for parameter, option in fixed.items():
            eta.parameter_set_options(parameter, [option])

        try:
            if eta.size == 1:
                sub_mdp = self.colored_mdp.build_assignment(eta)
                paynt.utils.error_handling.require_markov_chain_for_robust_search(sub_mdp, self.policy_parameters)
                paynt.utils.error_handling.require_markov_chain_for_conditional(sub_mdp, [self.prop])
            else:
                # No parent_selected_choices reuse hint: it assumes nested parameter spaces (true for AR's splitting), which Z3's CDCL backtracking does not
                # give.
                sub_mdp, _selected_choices = self.colored_mdp.build(eta)
        except paynt.utils.error_handling.DeadlockedDesigns as error:
            return self.check_skipped(fixed, polarity, error)
        robust_query = polarity is False and self.policy_parameters is not None
        if robust_query and eta.size > 1 and self.colored_mdp.states_without_a_choice(eta, sub_mdp.deciding_states):
            # a design of eta that gets stuck is not viable, and the sub-MDP holds the choices that the other designs take where it gets stuck: its worst case
            # says nothing about that design (only a robust search asks for `not viable`, as only there is viable(...) under a quantifier)
            self.cache.insert_inconclusive(fixed, polarity, self.epoch)
            return None
        self.mc_calls += 1
        if self.stat is not None:
            self.stat.iteration(sub_mdp)

        result = self._model_check(sub_mdp, polarity, eta.size > 1)
        if result.sat is None and eta.size == 1:
            # sound mode: the bounds leave the verdict of the design open, which no refinement decides; it is left out undecided, neither viable nor not
            self.undecided[tuple(sorted(fixed.items()))] = eta
            if polarity is False:
                self.cache.insert_inconclusive(fixed, polarity, self.epoch)
                return None
            return TheoryResult(list(fixed), None)
        if not self._refutes(result, polarity, eta.size > 1):
            self.cache.insert_inconclusive(fixed, polarity, self.epoch)
            return None
        if robust_query and eta.size > 1 and self._reaching is not None and sub_mdp.model_check_property(self._reaching, alt=True).sat is not True:
            # the least reward satisfies the property, but a design that misses the target has an infinite reward, which is not a valid value (see
            # Property.result_valid): the region may hold one
            self.cache.insert_inconclusive(fixed, polarity, self.epoch)
            return None

        # refuted: minimize the conflict by dropping every fixed parameter that isn't reachable (hence
        # irrelevant) in the induced sub-MDP
        relevant_parameters = self.relevant_parameters(eta, sub_mdp)
        conflict_parameters = [parameter for parameter in fixed if parameter in relevant_parameters]
        self._explore(conflict_parameters)

        exact = eta.size == 1
        # the value the region is sure to reach (in sound mode a bound, see PropertyResult.guaranteed_value)
        value = result.guaranteed_value
        self.cache.insert_refuted(fixed, polarity, conflict_parameters, self.epoch, value, exact)
        if polarity is False:
            self._record_worst_case(fixed, value, exact)
        return TheoryResult(conflict_parameters, value)

    def check_skipped(self, fixed: dict[int, int], polarity: bool, error: paynt.utils.error_handling.DeadlockedDesigns) -> TheoryResult | None:
        """Every design of the partial assignment leaves a state it reaches without a choice: none is viable, as each is skipped, so `viable(...)` is refuted
        and `not viable(...)` holds.

        In a robust search, a policy that gets stuck in an environment is thus not robust.
        """
        if polarity is False:
            self.cache.insert_inconclusive(fixed, polarity, self.epoch)
            return None
        logger.warning(error)
        relevant_parameters = self.colored_mdp.relevant_parameters(error.parameter_space, error.states)
        conflict_parameters = [parameter for parameter in fixed if parameter in relevant_parameters]
        self._explore(conflict_parameters)
        self.cache.insert_refuted(fixed, polarity, conflict_parameters, self.epoch, None, True)
        return TheoryResult(conflict_parameters, None)

    def _explore(self, conflict_parameters: list[int]) -> None:
        """Count the complete assignments that a refutation rules out, those that agree with it on conflict_parameters, as explored.

        An estimate, as refutations overlap.
        """
        if self.stat is None:
            return
        # a set: in a robust search, with a parameter per state, a conflict can hold tens of thousands of them
        conflict = set(conflict_parameters)
        pruning_estimate = math.prod(
            self.colored_mdp.parameter_space.parameter_num_options(parameter)
            for parameter in range(self.colored_mdp.parameter_space.num_parameters)
            if parameter not in conflict
        )
        assert self.stat.synthesizer.explored is not None
        self.stat.synthesizer.explored += pruning_estimate

    def relevant_parameters(self, eta: paynt.parameter_space.parameter_space.ParameterSpace, sub_mdp: Any) -> set[int]:
        """The parameters the sub-MDP C[eta] depends on (Theorem 6): fixing any other parameter differently cannot change it, so a conflict may drop them."""
        return self.colored_mdp.relevant_parameters(eta, sub_mdp.deciding_states)

    def _record_worst_case(self, fixed: dict[int, int], value: Any, exact: bool) -> None:
        """Account a refuted `not viable` literal, whose region's worst case is (bounded by) value, to its policy -- if the policy is fully fixed."""
        if self.policy_parameters is None or any(parameter not in fixed for parameter in self.policy_parameters):
            return
        self._sync_worst_case()
        policy = tuple(fixed[parameter] for parameter in self.policy_parameters)
        if value is None:
            self._worst_case_unknown.add(policy)
            return
        current = self._worst_case.get(policy)
        if current is None or (value > current.value if self.prop.minimizing else value < current.value):
            self._worst_case[policy] = WorstCase(value, exact)
        elif value == current.value and exact:
            current.exact = True

    def _sync_worst_case(self) -> None:
        if self._worst_case_epoch != self.epoch:
            self._worst_case = {}
            self._worst_case_unknown = set()
            self._worst_case_epoch = self.epoch

    def worst_case_bound(self, policy: dict[int, int]) -> WorstCase | None:
        """A bound on the worst case over the environments of policy -- sound once Z3 has reported policy as robust under the current threshold, as it then
        refuted every environment's `not viable` literal; None if there is no such bound.

        :param policy: {parameter: option} for every policy parameter
        """
        assert self.policy_parameters is not None, "worst-case bounds are only kept for a robust search"
        self._sync_worst_case()
        key = tuple(policy[parameter] for parameter in self.policy_parameters)
        if key in self._worst_case_unknown:
            return None
        return self._worst_case.get(key)

    def _refutes(self, result: paynt.specification.property_result.PropertyResult, polarity: bool, several_designs: bool) -> bool:
        """Whether result refutes the literal of the given polarity: the best case violates the property, or the worst case satisfies it."""
        if result.sat is polarity or result.sat is None:
            return False
        # an infinite best case over several designs says nothing about them (see Property.best_case_is_unknown)
        return not (polarity and several_designs and self.prop.best_case_is_unknown(result.value))

    def _model_check(self, sub_mdp: Any, polarity: bool, several_designs: bool) -> paynt.specification.property_result.PropertyResult:
        """The check of the literal of the given polarity on sub_mdp, by policy iteration where value iteration stops at the iteration cap
        (Property.max_minmax_iterations) and the refutation its value gives is not certified by the bound it has.

        A capped value can be off by orders of magnitude, so it must not refute on its own. A check that refutes nothing needs nothing more, nor does one
        whose lower bound shows the refutation: this keeps policy iteration, which is expensive, to the checks that need it. A refutation of `not viable` in
        a robust search also keeps its value as a bound on the worst case (see _record_worst_case), which a capped value is not, so policy iteration decides
        it. AR, CEGIS and Hybrid have no such fallback. In sound mode, a verdict the bounds leave open is undecided instead, and refuses nothing.
        """
        alt = polarity is False
        result = sub_mdp.model_check_property(self.prop, alt=alt)
        if self.prop.sound or not result.bounds.stopped_by_cap or not self._refutes(result, polarity, several_designs):
            return result
        if result.sat_uncertainty is None and not (alt and self.policy_parameters is not None):
            return result

        self.policy_iteration_checks += 1
        return self._model_check_with_environment(sub_mdp, alt, self._pi_environment())

    def _model_check_with_environment(self, sub_mdp: Any, alt: bool, environment: Any) -> paynt.specification.property_result.PropertyResult:
        formula = self.prop.formula if not alt else self.prop.formula_alt
        result = stormpy.model_checking(sub_mdp.model, formula, extract_scheduler=True, environment=environment)
        state = sub_mdp.initial_state
        bounds = paynt.specification.bounds.Bounds.read(result, state)
        return paynt.specification.property_result.PropertyResult(self.prop, result, result.get_value(state), bounds=bounds)

    def _pi_environment(self) -> Any:
        if self._policy_iteration_environment is None:
            env = stormpy.Environment()
            env.solver().min_max().method = stormpy.environments.MinMaxMethod.POLICY_ITERATION
            if not self.prop.sound:
                env.solver().min_max().maximal_number_of_iterations = self.prop.max_minmax_iterations
            if self.prop.negative_rewards:
                self.prop.use_solvers_for_negative_rewards(env.solver())
            self._policy_iteration_environment = env
        return self._policy_iteration_environment
