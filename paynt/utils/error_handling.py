"""The errors for what a coloring, a specification, a sketch or a synthesis method cannot do, kept out of the classes that come across them so that those stay
short: designs that leave a state without a choice, what an incomplete coloring does not support (a full parameter assignment that leaves several choices
enabled, see paynt.colored_mdp), a general coloring where the (parameter, option) pairs are needed, a hole where a sketch cannot have one (the reward of a
state, a label), a specification that an engine does not support, and a method that a feature does not run."""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import math
import os
import re
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, Any

import stormpy
import payntbind

import paynt.utils.coloring

import logging

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import paynt.colored_mdp
    import paynt.model.model
    import paynt.parameter_space.parameter_space
    import paynt.specification.property
    import paynt.task


class PayntError(Exception):
    """An error in what PAYNT is asked to do (the sketch, the specification, the options, or how they go together) rather than in PAYNT: the command line prints
    its message without a traceback."""


class InvalidInputError(PayntError, ValueError):
    """Input that PAYNT does not accept: a file that does not exist, an option that misses another one or names nothing, a model that a feature cannot
    handle."""


class UnsupportedError(PayntError, NotImplementedError):
    """Input that PAYNT does not support yet: a property or an option that an engine or a feature does not handle."""


def require_one_model(folder: str, models: list[str], extensions: tuple[str, ...]) -> None:
    """:param models: the files of the folder with one of the extensions"""
    if not models:
        raise InvalidInputError(f"the folder {folder} has no model file ({', '.join(extensions)})")
    if len(models) > 1:
        raise InvalidInputError(f"the folder {folder} has several models, give the name of one: {', '.join(models)}")


def require_properties_file(path: str | None) -> None:
    if path is not None and os.path.isfile(path):
        return
    folder = os.path.dirname(path or "") or "."
    others = sorted(name for name in os.listdir(folder) if name.endswith(".props")) if os.path.isdir(folder) else []
    raise InvalidInputError(f"the properties file {path} does not exist" + (f", give the name of one: {', '.join(others)}" if others else ""))


class StateWithoutChoice(RuntimeError):
    """The choices from which a sub-MDP is built leave a state that they reach without a choice (see paynt.model.model.SubmodelBuilder.restrict)."""


class DeadlockedDesigns(ValueError):
    """Every design of a parameter space leaves a state that it reaches without a choice (a deadlock).

    Such a design is skipped: an engine leaves it out, with a
    warning, as if it were not in the parameter space.
    """

    def __init__(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, state: int, valuation: str, states: list[int]):
        """:param state: a state of the underlying MDP that the designs reach and leave without a choice
        :param valuation: its variables, as text
        :param states: the states whose choices make it so: every design that selects the same choices there deadlocks too (see
            ColoredMdp.relevant_parameters)
        """
        self.parameter_space = parameter_space
        self.state = state
        self.states = states
        designs = f"design {parameter_space}" if parameter_space.size == 1 else f"the {parameter_space.size} designs of {parameter_space}"
        where = f"state {state} ({valuation})" if valuation else f"state {state}"
        super().__init__(f"skipping {designs}: {where} is reachable and keeps no choice")


@contextlib.contextmanager
def raise_deadlocked_design(
    colored_mdp: paynt.colored_mdp.ColoredMdp, choices: Any, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
) -> Generator[None]:
    """Build the model of a design in the block; if a state it reaches keeps no choice, raise DeadlockedDesigns.

    :param choices: the choices of the underlying MDP that the coloring enabled for parameter_space (one design), from which the block builds
    """
    try:
        yield
    except StateWithoutChoice:
        raise _deadlocked_design(colored_mdp, choices, parameter_space) from None


def choices_avoiding_deadlocks(
    colored_mdp: paynt.colored_mdp.ColoredMdp, choices: Any, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
) -> tuple[Any, list[int]]:
    """Of the choices of parameter_space, which leave a state they reach without a choice, those that keep away from such states.

    A design that keeps a choice in every state it reaches takes only such choices, so the sub-MDP of these holds every design of parameter_space that is not
    skipped.

    :return: (1) those choices
    :return: (2) the states that the choices of parameter_space reach, whose choices decide (1)
    :raises DeadlockedDesigns: if parameter_space is a single design, or if no design keeps away from such states
    """
    deadlocked = _deadlocked_design(colored_mdp, choices, parameter_space)
    if parameter_space.size == 1:
        raise deadlocked
    avoiding, reached = _choices_avoiding_states_without_choice(colored_mdp, choices)
    if avoiding is None:
        # every policy reaches such a state, so every design does: what decides it are the choices of the states reached
        raise DeadlockedDesigns(parameter_space, deadlocked.state, _valuation(colored_mdp, deadlocked.state), reached)
    return avoiding, reached


def _deadlocked_design(
    colored_mdp: paynt.colored_mdp.ColoredMdp, choices: Any, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace
) -> DeadlockedDesigns:
    """DeadlockedDesigns for the choices of parameter_space, which leave a state they reach without a choice."""
    path = _path_to_state_without_choice(colored_mdp, choices)
    assert path is not None, "the choices leave no state they reach without a choice"
    # a design that selects the same choices in the states on the path reaches the last one as well, and keeps no choice there either
    return DeadlockedDesigns(parameter_space, path[-1], _valuation(colored_mdp, path[-1]), path)


def _path_to_state_without_choice(colored_mdp: paynt.colored_mdp.ColoredMdp, choices: Any) -> list[int] | None:
    """A shortest path from the initial state, through the choices, to a state that keeps none of them: its states, that one last.

    None if every state that the choices reach keeps one.
    """
    row_groups = colored_mdp.underlying_mdp.nondeterministic_choice_indices
    predecessor: dict[int, int | None] = {int(state): None for state in colored_mdp.underlying_mdp.initial_states}
    queue = collections.deque(predecessor)
    while queue:
        state = queue.popleft()
        enabled = [choice for choice in range(row_groups[state], row_groups[state + 1]) if choices[choice]]
        if not enabled:
            path = [state]
            while (previous := predecessor[path[-1]]) is not None:
                path.append(previous)
            return path[::-1]
        for choice in enabled:
            for destination in colored_mdp.choice_destinations[choice]:
                if destination not in predecessor:
                    predecessor[destination] = state
                    queue.append(destination)
    return None


def _choices_avoiding_states_without_choice(colored_mdp: paynt.colored_mdp.ColoredMdp, choices: Any) -> tuple[Any, list[int]]:
    """The largest subset of the choices that never leads to a state without one of them: a policy that takes only these never reaches such a state, and one
    that takes another one can. Only the states that the choices reach from the initial state count.

    :return: (1) the subset, as a choice mask, or None if the initial state keeps none of it
    :return: (2) the states that the choices reach
    """
    row_groups = colored_mdp.underlying_mdp.nondeterministic_choice_indices
    enabled: dict[int, list[int]] = {}
    queue = collections.deque(int(state) for state in colored_mdp.underlying_mdp.initial_states)
    reached = set(queue)
    while queue:
        state = queue.popleft()
        enabled[state] = [choice for choice in range(row_groups[state], row_groups[state + 1]) if choices[choice]]
        for choice in enabled[state]:
            for destination in colored_mdp.choice_destinations[choice]:
                if destination not in reached:
                    reached.add(destination)
                    queue.append(destination)

    # remove the choices into a state without one until none is left
    source = {choice: state for state, state_choices in enabled.items() for choice in state_choices}
    into: dict[int, list[int]] = collections.defaultdict(list)
    for choice in source:
        for destination in colored_mdp.choice_destinations[choice]:
            into[destination].append(choice)
    kept = {state: len(state_choices) for state, state_choices in enabled.items()}
    removed: set[int] = set()
    stuck = [state for state, count in kept.items() if count == 0]
    while stuck:
        for choice in into[stuck.pop()]:
            if choice in removed:
                continue
            removed.add(choice)
            kept[source[choice]] -= 1
            if kept[source[choice]] == 0:
                stuck.append(source[choice])

    if any(kept[int(state)] == 0 for state in colored_mdp.underlying_mdp.initial_states):
        return None, sorted(reached)
    avoiding = stormpy.datastructures.BitVector(colored_mdp.underlying_mdp.nr_choices, False)
    for choice in source:
        if choice not in removed:
            avoiding.set(choice, True)
    return avoiding, sorted(reached)


def _valuation(colored_mdp: paynt.colored_mdp.ColoredMdp, state: int) -> str:
    """The variables of a state of the underlying MDP, as text; empty without state valuations."""
    model = colored_mdp.underlying_mdp
    if not model.has_state_valuations():
        return ""
    valuations = model.state_valuations
    variables = sorted((variable for variable in valuations.get_all_variables() if "_loc_prism2jani_" not in variable.name), key=lambda variable: variable.name)
    return ", ".join(f"{variable.name}={_value_text(model, state, variable)}" for variable in variables)


def _value_text(model: Any, state: int, variable: Any) -> str:
    """A variable of a state as text.

    A real one (a reward) is stored as a double, or as a rational in exact mode, which neither to_json nor get_value reads in both modes.
    """
    valuations = model.state_valuations
    if variable.has_rational_type():
        value = valuations.get_rational_value(state, variable) if model.is_exact else valuations.get_double_value(state, variable)
    else:
        value = valuations.get_value(state, variable)
    return str(value)


def require_eventually(prop: paynt.specification.property.Property) -> None:
    """Raise NotImplementedError if prop is an until formula that is checked as it is, or a conditional property, for code that needs a target to reach.

    An until formula `phi1 U phi2` is checked as `F phi2` when no state where neither side holds can reach phi2 (see Property.transform_until_to_eventually);
    otherwise only model checking supports it.
    """
    if prop.is_until:
        raise UnsupportedError(
            f"{prop} is checked as an until formula, which this needs as reaching a target: a state where neither side holds can reach the right side "
            "(an until formula is read as reaching its right side when Storm makes such states absorbing, as it does for a model built for this formula alone "
            "with atomic sides)"
        )
    if prop.is_conditional:
        raise UnsupportedError(f"{prop} is a conditional property, which this needs as reaching a target")


def require_single_property_on_nondeterministic_model(model: paynt.model.model.Mdp, specification: paynt.specification.property.Specification) -> None:
    """Raise NotImplementedError if the model still has nondeterminism and the specification has several properties.

    A full parameter assignment of an incomplete coloring, or of an MDP family (whose policy is not a parameter), leaves several choices enabled, and each
    property is checked in its own direction, with the best resolution of those choices for it: several properties would each be given a policy of their own
    instead of a common one.
    """
    if not model.is_deterministic and specification.num_properties > 1:
        raise UnsupportedError(
            f"cannot check {specification.num_properties} properties on a model that still has nondeterminism: when a parameter assignment leaves several "
            "choices enabled (an incomplete coloring, or an MDP family, whose policy is not a parameter), each property would be given a policy of its own for "
            "them, so only a single property is supported"
        )


def require_markov_chain_for_conditional(model: paynt.model.model.Mdp, properties: Sequence[paynt.specification.property.Property]) -> None:
    """Raise NotImplementedError if the model of a design still has nondeterminism and a property is conditional.

    The choices that a design of an incomplete coloring leaves are resolved by model checking, as if each such state had a parameter of its own; Storm's best
    scheduler for a conditional property has memory, so it may do better than any such resolution.
    """
    conditionals = [str(prop).strip() for prop in properties if prop.is_conditional]
    if conditionals and not model.is_deterministic:
        raise UnsupportedError(
            f"cannot check the conditional property {'; '.join(conditionals)} on a model that still has nondeterminism (an incomplete coloring): Storm's best "
            "scheduler for it has memory, whereas the choices a parameter assignment leaves are to be resolved by a policy without memory"
        )


@contextlib.contextmanager
def storm_parse_error() -> Generator[None]:
    """Raise an error of Storm parsing the input in the block as InvalidInputError, with Storm's message, which the command line prints without a traceback."""
    try:
        yield
    except RuntimeError as error:
        raise InvalidInputError(str(error)) from error


def require_constraint_or_objective(formula: Any) -> None:
    """Raise NotImplementedError unless formula is a probability or reward property, ValueError unless it has either a bound or a direction to optimize."""
    if not (formula.is_probability_operator_formula or formula.is_reward_operator_formula):
        raise UnsupportedError(f"{formula} is not supported: a property is a probability (P) or a reward (R) property")
    if formula.has_bound == formula.has_optimality_type:
        raise InvalidInputError(
            f'{formula} is neither a constraint with a bound (e.g. P>=0.9 [F "goal"]) nor an objective with a direction (e.g. Pmax=? [F "goal"])'
        )


def require_labels(specification: paynt.specification.property.Specification, labels: set[str]) -> None:
    """Raise InvalidInputError if a property uses a label that is not one of labels, those of the model."""
    for prop in specification.all_properties():
        # Storm prints a label in quotes, as it does the name of a reward model, after R{
        used = set(re.findall(r'"([^"]*)"', re.sub(r'\{"[^"]*"\}', "", str(prop.formula))))
        unknown = sorted(used - labels)
        if unknown:
            known = f"; it has {', '.join(sorted(labels))}" if len(labels) <= 20 else ""
            raise InvalidInputError(f"{prop} uses the label {', '.join(unknown)}, which the model does not have{known}")


def require_labels_of_program(specification: paynt.specification.property.Specification, program: Any) -> None:
    """Raise InvalidInputError if a property uses a label that the PRISM program does not define, before Storm builds its model, which stops at such a label."""
    # Storm's builder adds these to the labels of the program
    require_labels(specification, {label.name for label in program.labels} | {"init", "deadlock", "overlap_guards"})


def require_labels_and_reward_models(specification: paynt.specification.property.Specification, model: Any) -> None:
    """Raise InvalidInputError if a property uses a label or a reward model that the model does not have, or a reward property names no reward model while the
    model has several."""
    require_labels(specification, set(model.labeling.get_labels()))
    reward_models = sorted(model.reward_models)
    for prop in specification.all_properties():
        formula = prop.formula
        if not formula.is_reward_operator_formula:
            continue
        if not reward_models:
            raise InvalidInputError(f"{prop} is a reward property, but the model has no reward models")
        if formula.has_reward_model_name() and formula.reward_name not in reward_models:
            raise InvalidInputError(f"{prop} uses the reward model {formula.reward_name}, which the model does not have; it has {', '.join(reward_models)}")
        if not formula.has_reward_model_name() and len(reward_models) > 1:
            raise InvalidInputError(
                f'{prop} names no reward model, but the model has several: {", ".join(reward_models)}; name one, e.g. R{{"{reward_models[0]}"}}'
            )


def require_conditional_reachability(formula: Any) -> None:
    """Raise NotImplementedError if formula is conditional, but not a conditional reachability probability P[F target || F condition], the only kind supported
    (see paynt.utils.conditional)."""
    conditional = getattr(formula, "subformula", None)
    if not isinstance(conditional, stormpy.logic.ConditionalFormula):
        return
    sides = [conditional.main_subformula, conditional.conditional_subformula]
    if not formula.is_probability_operator_formula or any(type(side) is not stormpy.logic.EventuallyFormula for side in sides):
        raise UnsupportedError(f"{formula} is not supported: the only conditional properties supported are P[F target || F condition]")


def require_no_conditional(specification: paynt.specification.property.Specification, what: str, alternative: str | None = None) -> None:
    """Raise NotImplementedError if the specification has a conditional property (see paynt.utils.conditional), which `what` (a noun phrase) does not
    support."""
    conditionals = [str(prop).strip() for prop in specification.all_properties() if prop.is_conditional]
    if conditionals:
        message = f"{what} does not support conditional properties such as {'; '.join(conditionals)}"
        raise UnsupportedError(message if alternative is None else f"{message}; {alternative}")


def require_single_conditional(specification: paynt.specification.property.Specification, what: str) -> paynt.specification.property.Property:
    """The conditional property of the specification; raise ValueError unless there is exactly one, which `what` (a noun phrase) needs."""
    conditionals = [prop for prop in specification.all_properties() if prop.is_conditional]
    if len(conditionals) != 1:
        raise InvalidInputError(f"{what} needs exactly one conditional property P[F target || F condition], got {len(conditionals)}")
    return conditionals[0]


def require_sketch_kind_for_conditional(specification: paynt.specification.property.Specification, feature_kind: str) -> None:
    """Raise NotImplementedError if the specification has a conditional property and the sketch is neither a plain one (feature_kind "generic") nor a POMDP, the
    only kinds on which they are checked."""
    if feature_kind not in ("generic", "pomdp"):
        require_no_conditional(specification, f"synthesis over a {feature_kind!r} sketch", "they are supported for plain sketches and POMDPs only")


def require_shared_conditional_parameters(task: paynt.task.SynthesisTask, what: str) -> None:
    """Raise NotImplementedError under --conditional-parameters per-phase, which `what` (a noun phrase) does not support."""
    if task.conditional_parameters != "shared":
        raise UnsupportedError(f"{what} does not support --conditional-parameters {task.conditional_parameters}")


def require_no_maximizing_reward(specification: paynt.specification.property.Specification) -> None:
    """Raise NotImplementedError if the specification maximizes a reward (an objective, or a constraint R>= or R>), which CEGIS, and hybrid with it, does not
    support."""
    if specification.contains_maximizing_reward_properties:
        raise UnsupportedError("CEGIS (also inside hybrid) does not support maximizing reward properties; use --engine ar, onebyone or smpmc")


def require_floating_point(use_exact: bool, what: str, alternative: str = "") -> None:
    """Raise NotImplementedError if exact synthesis (--exact) is asked of what, which computes with floating-point numbers only.

    :param alternative: what to do instead, appended after a semicolon
    """
    if use_exact:
        message = f"{what} does not support exact synthesis (--exact)"
        raise UnsupportedError(message + (f"; {alternative}" if alternative else ""))


#: the end of the reason why what needs Storm's scheduler of an MDP (AR and what is built on it) cannot handle a step-bounded property
NO_SCHEDULER_FOR_STEP_BOUNDS = "Storm gives no scheduler for them, as the best policy depends on the step"


def require_no_step_bounds(specification: paynt.specification.property.Specification, what: str, reason: str, alternative: str) -> None:
    """Raise NotImplementedError if a property of the specification is step-bounded (see Property.is_step_bounded), which `what` does not support.

    :param what: what does not support them, as a noun phrase, e.g. "AR (also inside hybrid)"
    :param reason: why not
    :param alternative: what to do instead
    """
    bounded = [str(prop).strip() for prop in specification.all_properties() if prop.is_step_bounded]
    if bounded:
        raise UnsupportedError(f"{what} does not support step-bounded properties such as {'; '.join(bounded)}: {reason}; {alternative}")


def require_probability_properties(specification: paynt.specification.property.Specification, what: str, alternative: str) -> None:
    """Raise NotImplementedError if the specification has a reward property, which `what` (a noun phrase) does not support."""
    rewards = [str(prop).strip() for prop in specification.all_properties() if prop.reward]
    if rewards:
        raise UnsupportedError(f"{what} supports only probability properties, not {'; '.join(rewards)}; {alternative}")


def require_single_property(specification: paynt.specification.property.Specification) -> None:
    """Raise NotImplementedError if the specification has several properties, which SMPMC does not support."""
    if specification.num_properties > 1:
        raise UnsupportedError(
            "SMPMC currently supports a single property: either one plain threshold constraint or one optimality objective, not both together and not "
            "several constraints at once"
        )


def require_markov_chain_for_robust_search(model: paynt.model.model.Mdp, policy_parameters: list[int] | None) -> None:
    """Raise NotImplementedError if a robust search (policy_parameters is not None) is given the model of a full assignment that still has nondeterminism.

    With the policy chosen before the environment, `viable` is judged by the best case and `not viable` by the worst, and in the gap between them neither
    literal is ever refuted: Z3 would end with "unknown". The choices left would have to be policy parameters.
    """
    if policy_parameters is not None and not model.is_deterministic:
        raise UnsupportedError(
            "robust synthesis does not support an incomplete coloring: a full parameter assignment leaves several choices enabled, and the policy "
            "has to be chosen before the environment, so it must be given by parameters"
        )


def require_robust_search_options(task: paynt.task.SynthesisTask, method: str, sound: bool) -> None:
    """Raise NotImplementedError for what the engine `method` does not support with universally quantified parameters (robust synthesis)."""
    what = "robust synthesis (universally quantified parameters)"
    require_no_conditional(task.specification, what)
    if task.constraint_name not in (None, "exists", "exists_forall"):
        raise UnsupportedError(f"{what} does not support --constraint {task.constraint_name}")
    if method != "smpmc":
        require_unsound_mode(sound, f"{what} with engine {method!r}", "its worst cases are not certified by bounds", "use --engine smpmc")


def require_search_settings_read(settings: dict[str, Any], read: Sequence[str], what: str) -> None:
    """Raise InvalidInputError for an AR search setting (see paynt.synthesizer._cli) that was given, but that the search of what (a noun phrase) does not
    read."""
    for name in settings:
        if name not in read:
            raise InvalidInputError(f"--ar-{name.replace('_', '-')} does not apply to {what}, whose search does not read it")


def require_robust_result_to_verify(verify_robust: bool, method: str, has_forall: bool) -> None:
    """Raise ValueError for --smpmc-verify-robust where there is no robust result of SMPMC to verify."""
    if verify_robust and (method != "smpmc" or not has_forall):
        raise InvalidInputError(
            "--smpmc-verify-robust verifies a robust result of SMPMC: it needs --engine smpmc and universally quantified parameters (see --forall)"
        )


def require_no_opponent(feature_kind: str) -> None:
    """Raise ValueError for --forall on a game, whose opponent's parameters are the universally quantified ones."""
    if feature_kind == "posmg":
        raise InvalidInputError("--forall does not apply to a POSMG: the parameters of the opponent's choices are universally quantified already")


def require_markov_chain_members(colored_mdp: paynt.colored_mdp.ColoredMdp) -> None:
    """Raise NotImplementedError if some full assignment leaves a state several choices (an incomplete coloring, see ColoredMdp.build_assignment).

    With universally quantified parameters, a design leaves the choices of the environment (or the opponent), which are checked in the worst case: a choice left
    by no parameter would be neither the design's nor the environment's.
    """
    colors = colored_mdp.choice_colors()
    row_groups = colored_mdp.underlying_mdp.nondeterministic_choice_indices
    for state in range(colored_mdp.underlying_mdp.nr_states):
        choices = range(row_groups[state], row_groups[state + 1])
        if len(choices) < 2:
            continue
        # choices colored over the same parameters exclude each other unless colored identically, others unless they disagree on a parameter they share
        state_colors = [dict(colors[choice]) for choice in choices]
        if len({frozenset(color) for color in state_colors}) == 1:
            compatible = len({tuple(sorted(color.items())) for color in state_colors}) < len(state_colors)
        else:
            compatible = any(
                all(color2.get(parameter, option) == option for parameter, option in color1.items())
                for color1, color2 in itertools.combinations(state_colors, 2)
            )
        if compatible:
            raise UnsupportedError(
                "robust synthesis (universally quantified parameters) does not support an incomplete coloring: some full parameter assignment leaves several "
                f"choices in state {state}, which would be neither the design's nor the environment's"
            )


def require_pair_list_coloring(coloring: Any, what: str, alternative: str | None = None) -> None:
    """Raise NotImplementedError if coloring is a general coloring.

    For code that reads the coloring's (parameter, option) pairs back (getChoiceToAssignment, collectHoleOptions, ...): a general coloring is an arbitrary
    formula per choice, so it has none.

    :param what: what needs the pairs, as a noun phrase, e.g. "the policy tree"
    :param alternative: what to do instead, if anything
    """
    if paynt.utils.coloring.is_general_coloring(coloring):
        message = f"cannot use a general coloring for {what}: it has no (parameter, option) pairs to read back"
        raise UnsupportedError(message if alternative is None else f"{message}; {alternative}")


def require_supported_method(method: str, supported: Sequence[str], what: str) -> None:
    """Raise ValueError unless method is one of the engines that `what` (a noun phrase, e.g. "decision-tree synthesis") can run."""
    if method not in supported:
        raise InvalidInputError(f"{what} supports engine {_one_of([repr(name) for name in supported])}, got {method!r}")


def require_finite_optimum_for_dtnest(optimum: Any) -> None:
    """Raise UnsupportedError for an infinite value of the best scheduler, which no tree is close to."""
    if optimum == math.inf:
        raise UnsupportedError(
            "dtnest accepts trees whose value is close to that of the best scheduler, which is infinite here: use decision-tree synthesis without --dtnest"
        )


def require_mdp_for_dtnest(is_pomdp: bool) -> None:
    """Raise UnsupportedError for dtnest on a POMDP: it takes the best scheduler of the MDP as the tree to approximate, which a tree over the observations need
    not come close to."""
    if is_pomdp:
        raise UnsupportedError(
            "dtnest does not support POMDPs: it accepts only trees close to the value of the best scheduler of the MDP, which a tree over the observations "
            "need not reach; use decision-tree synthesis without --dtnest"
        )


def require_pomdp_for_fsc_with_trees(is_pomdp: bool, fsc_with_trees: bool) -> None:
    """Raise UnsupportedError for --fsc-with-trees on an MDP, which has no FSCs."""
    if fsc_with_trees and not is_pomdp:
        raise UnsupportedError("--fsc-with-trees synthesizes an FSC of a POMDP: use --tree-depth alone for an MDP")


def require_few_states_to_draw(num_states: int, limit: int = 60) -> None:
    """Raise InvalidInputError for a picture of too many states to be of use."""
    if num_states > limit:
        raise InvalidInputError(f"a picture of {num_states} states would not be readable, the limit is {limit}")


def require_no_assignment_to_draw(assignment: Any, kind: str) -> None:
    """Raise UnsupportedError for a solution whose parameters are not those of the choices of the model: the tests of a tree, or the rules of an FSC."""
    if assignment is not None:
        raise UnsupportedError(f"the model of a problem of kind {kind!r} is drawn without a solution, which Result.to_graphviz draws")


def require_choice_labels(model: Any) -> None:
    """Raise InvalidInputError if the choices of a given model have no labels, which PAYNT takes for the names of their actions."""
    if not model.has_choice_labeling():
        raise InvalidInputError("the choices of the model have no labels to name their actions: build it with choice labels, as paynt.build_model does")


def require_state_valuations(mdp: Any) -> None:
    """Raise InvalidInputError if the MDP has no state valuations, which its decision trees read."""
    if not mdp.has_state_valuations():
        raise InvalidInputError("a decision tree tests the variables of the states, but the model has no state valuations")


def require_observation_valuations(pomdp: Any) -> None:
    """Raise InvalidInputError for a tree over a POMDP without observation valuations (a DRN model has none): the tree has nothing to read."""
    if not pomdp.has_observation_valuations():
        raise InvalidInputError(
            "decision-tree synthesis of a POMDP reads its observation valuations, which this POMDP does not have (a DRN model has none): "
            "give it as a PRISM program, or drop --tree-depth to synthesize an FSC"
        )


def require_no_tree_depth(tree_depth_given: bool, what: str) -> None:
    """Raise UnsupportedError for --tree-depth on a model that decision-tree synthesis does not support, which would otherwise ignore it."""
    if tree_depth_given:
        raise UnsupportedError(f"decision-tree synthesis does not support {what}: drop --tree-depth to synthesize an FSC")


def require_scheduler_mapping_without_memory(memory_size: int, scheduler_path: str | None) -> None:
    """Raise UnsupportedError for mapping a scheduler to a tree over a POMDP with memory: the scheduler has none."""
    if memory_size > 1 and scheduler_path is not None:
        raise UnsupportedError("--tree-map-scheduler maps a scheduler without memory: use it without --fsc-memory-size")


def require_method_ar(method: str, what: str, reason: str) -> None:
    """Raise ValueError unless method is "ar", the only engine that what (a noun phrase, e.g. "mapping a scheduler to a tree") runs, for the given reason."""
    if method != "ar":
        raise InvalidInputError(f"{what} does not support engine {method!r}: {reason}; use --engine ar")


#: how messages name each kind of sketch (ColoredMdp.feature_kind)
SKETCH_KINDS = {
    "generic": "a Markov chain sketch",
    "dt": "an MDP without holes (decision-tree synthesis)",
    "dt_pomdp": "a POMDP given --tree-depth (decision-tree synthesis)",
    "family": "an MDP sketch (a family of MDPs)",
    "pomdp": "a POMDP",
    "decpomdp": "a Dec-POMDP",
    "posmg": "a POSMG",
    "pomdp_family": "a POMDP sketch (a family of POMDPs)",
}


def sketch_kind(colored_mdp_factory: Any) -> str:
    """The kind of sketch the factory makes, as SKETCH_KINDS names it: its feature_kind, except that a POMDP given to decision-tree synthesis is "dt_pomdp"."""
    kind: str = colored_mdp_factory.feature_kind
    return "dt_pomdp" if kind == "dt" and getattr(colored_mdp_factory, "is_pomdp", False) else kind


def require_known_options(given: Sequence[str], known: Sequence[str], sketch_kind: str) -> None:
    """Raise InvalidInputError for an option of paynt.load, from_model or from_coloring that a problem of this kind does not have."""
    for name in given:
        if name not in known:
            raise InvalidInputError(f"there is no option {name!r} for {SKETCH_KINDS[sketch_kind]}, the options are: {', '.join(sorted(known))}")


def require_sketch_kind(option: str, sketch_kind: str, kinds: Sequence[str]) -> None:
    """Raise ValueError if option, a command-line option that was given, does not apply to a sketch of this kind (see SKETCH_KINDS), only to those of the given
    kinds."""
    if sketch_kind not in kinds:
        applies_to = _one_of([SKETCH_KINDS[kind] for kind in kinds])
        raise InvalidInputError(f"{option} does not apply to {SKETCH_KINDS[sketch_kind]}, only to {applies_to}")


def _one_of(names: Sequence[str]) -> str:
    """The names joined as "a, b or c"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def require_no_custom_constraint(constraint_name: str | None, what: str) -> None:
    """Raise NotImplementedError if a custom constraint (--constraint) other than the plain existential one is asked of what (a noun phrase), which has no way
    to keep to it."""
    if constraint_name not in (None, "exists"):
        raise UnsupportedError(f"{what} does not support --constraint {constraint_name}; use --engine onebyone, cegis or smpmc")


def require_unsound_mode(sound: bool, what: str, reason: str, alternative: str | None = None) -> None:
    """Raise NotImplementedError in sound mode (--sound) for what (a noun phrase), whose verdicts it cannot certify for the given reason."""
    if sound:
        message = f"--sound does not support {what}: {reason}"
        raise UnsupportedError(message if alternative is None else f"{message}; {alternative}")


def require_sound_specification(specification: paynt.specification.property.Specification, sound: bool, certify: bool = False) -> None:
    """In sound mode, raise NotImplementedError for a discounted reward, which Storm gives no bounds, and warn that conditional values are trusted to the
    precision (see paynt.utils.conditional.bounds_of).

    With --certify, raise it for every property that Storm gives no certificate.
    """
    if certify:
        uncertifiable = [str(prop).strip() for prop in specification.all_properties() if not payntbind.synthesis.is_certifiable(prop.formula)]
        if uncertifiable:
            raise UnsupportedError(
                f"--certify does not support {'; '.join(uncertifiable)}: Storm gives certificates only for unbounded reachability probabilities and "
                "expected rewards until reaching a target"
            )
    if not sound:
        return
    discounted_kinds = (stormpy.logic.DiscountedCumulativeRewardFormula, stormpy.logic.DiscountedTotalRewardFormula)
    discounted = [str(prop).strip() for prop in specification.all_properties() if isinstance(prop.formula.subformula, discounted_kinds)]
    if discounted:
        raise UnsupportedError(f"--sound does not support discounted rewards such as {'; '.join(discounted)}: Storm gives their values no bounds")
    conditionals = [str(prop).strip() for prop in specification.all_properties() if prop.is_conditional]
    if conditionals:
        logger.warning(
            f"--sound: Storm gives conditional values such as {'; '.join(conditionals)} no bounds, so they are trusted to the model checking precision"
        )


def require_no_negative_rewards_in_sound_mode(negative: list[paynt.specification.property.Property], sound: bool, certify: bool) -> None:
    """In sound mode, raise NotImplementedError for negative, the expected rewards with a negative reward: Storm's bounds on them can be wrong, and it gives
    them no certificate."""
    if negative and (sound or certify):
        properties = "; ".join(str(prop).strip() for prop in negative)
        option, reason = ("--certify", "Storm gives them no certificates") if certify else ("--sound", "Storm's bounds do not hold for them")
        raise UnsupportedError(f"{option} does not support negative rewards, as in {properties}: {reason}")


def require_no_negative_rewards(negative_rewards: bool) -> None:
    """Raise NotImplementedError for negative rewards, which CEGIS, and hybrid with it, does not support: a counterexample counts no reward for the states it
    leaves out, which bounds their value only if no reward is negative."""
    if negative_rewards:
        raise UnsupportedError("CEGIS (also inside hybrid) does not support negative rewards; use --engine ar, onebyone or smpmc")


def _identifiers(expression: Any) -> set[str]:
    """The identifiers in an expression of the JSON form of a JANI model: the strings of the expression other than the operators and the comments, which include
    the names of the functions that it calls."""
    found: set[str] = set()
    stack = [expression]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.add(item)
        elif isinstance(item, dict):
            stack.extend(value for key, value in item.items() if key not in ("op", "comment"))
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _holes_of(model: dict[str, Any], holes: Sequence[str]) -> dict[str, set[str]]:
    """For every hole, constant and function of the JANI model (in JSON form) that depends on a hole, the holes that it depends on: a hole on itself, a constant
    or a function (a PRISM formula) on the holes of its definition."""
    depends_on: dict[str, set[str]] = {hole: {hole} for hole in holes}
    definitions = [(constant["name"], constant["value"]) for constant in model.get("constants", []) if "value" in constant]
    definitions += [(function["name"], function["body"]) for function in model.get("functions", [])]
    changed = True
    while changed:
        changed = False
        for name, definition in definitions:
            reached = set().union(*(depends_on.get(identifier, set()) for identifier in _identifiers(definition)))
            known = depends_on.get(name, set())
            if not reached <= known:
                depends_on[name] = known | reached
                changed = True
    return depends_on


def require_no_holes_in_state_values(jani: Any, holes: Sequence[str]) -> None:
    """Raise ValueError if the reward of a state, or a label, depends on a hole of the sketch.

    The unfolder substitutes the options of the holes into the edges of the JANI model, but the reward of a state and a label are transient values of its
    location, which it does not touch: the hole would stay in them, undefined, and the reward or the label would come out wrong without any error.

    :param jani: the JANI model of the sketch, with the holes as undefined constants
    :param holes: the names of the holes
    """
    model = json.loads(str(jani))
    depends_on = _holes_of(model, holes)
    kinds = {
        variable["name"]: "label" if variable.get("type") == "bool" else "state reward" for variable in model.get("variables", []) if variable.get("transient")
    }
    for automaton in model.get("automata", []):
        for location in automaton.get("locations", []):
            for transient_value in location.get("transient-values", []):
                used = sorted(set().union(*(depends_on.get(identifier, set()) for identifier in _identifiers(transient_value["value"]))))
                if used:
                    name = transient_value["ref"]
                    kind = kinds.get(name, "state reward")
                    instead = (
                        "Use the hole in the reward of a transition ([action] guard : value;) instead."
                        if kind == "state reward"
                        else "Put the condition into the property, or into the guards of the commands, instead."
                    )
                    raise InvalidInputError(
                        f"the {kind} {name!r} depends on the hole{'s' if len(used) > 1 else ''} {', '.join(used)}, which is not supported: PAYNT substitutes "
                        f"the options of a hole into the transitions of the model, which the reward of a state and a label are not on, so the hole would stay "
                        f"in it unresolved. {instead}"
                    )
