"""Internal support for the DT feature: the DtInfo companion dataclass (attached as ColoredMdp.feature_info for feature_kind "dt") and functions that interpret
it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import json
import textwrap

import graphviz
import stormpy
import payntbind

import paynt.colored_mdp
import paynt.dt.decision_tree
import paynt.model.model
import paynt.parameter_space.parameter_space
import paynt.pomdp._utils
import paynt.pomdp.fsc
import paynt.task
import paynt.utils.error_handling
import paynt.utils.export

import logging

logger = logging.getLogger(__name__)

# label for action executing a random action selection
DONT_CARE_ACTION_LABEL = "__random__"

# inner search engines DtSynthesizer can run against each tree unfolding, see make_inner_synthesizer; not Hybrid, which needs AR over the general coloring of
# the other engines (ColoringGeneral), or CEGIS over AR's ColoringSmt, which has no counterexamples
DT_INNER_METHODS = ("onebyone", "ar", "cegis", "smpmc")


@dataclass(kw_only=True)
class DtInfo:
    # MDP identity, stable across every reset_tree() call (not just this one tree/depth)
    action_labels: list[str]
    choice_to_action: list[int]
    state_is_relevant: list[bool]
    state_is_relevant_bv: Any
    variables: list[Any]
    relevant_state_valuations: list[Any]
    # specific to this tree/depth
    decision_tree: paynt.dt.decision_tree.DecisionTree
    is_action_parameter: list[bool]
    is_decision_parameter: list[bool]
    is_variable_parameter: list[bool]
    # dtnest-only (paynt.dt.dtnest.synthesizer.DtNest): the externally-learned/incrementally-rebuilt tree
    # dtnest works from, distinct from decision_tree above (the AR-search's own tree template). Not part
    # of plain DtSynthesizer's contract -- declared here purely so their type is known at every dtnest
    # read site, not because every "dt" colored MDP genuinely has one.
    tree_helper: Any = None
    tree_helper_tree: paynt.dt.decision_tree.DecisionTree | None = None


def hint_first(
    parameter_space: paynt.parameter_space.parameter_space.ParameterSpace,
    hint_space: paynt.parameter_space.parameter_space.ParameterSpace,
    info: DtInfo,
) -> list[paynt.parameter_space.parameter_space.ParameterSpace]:
    """Split parameter_space into hint_space, one of its subspaces, and disjoint subspaces that cover the rest of it, so that no design is searched twice.

    The options of a variable parameter left out by the hint become contiguous ranges below and above the hint: only a range is a predicate of a decision tree
    node.
    """
    spaces = [hint_space]
    prefix = parameter_space.copy()
    for parameter in range(parameter_space.num_parameters):
        options = parameter_space.parameter_options(parameter)
        hint_options = hint_space.parameter_options(parameter)
        if hint_options == options:
            continue
        if info.is_variable_parameter[parameter]:
            assert len(hint_options) == 1
            position = options.index(hint_options[0])
            rest_options = [part for part in (options[:position], options[position + 1 :]) if part]
        else:
            rest_options = [[option for option in options if option not in hint_options]]
        for part in rest_options:
            spaces.append(prefix.assume_parameter_options_copy(parameter, part))
        prefix.parameter_set_options(parameter, hint_options)
    assert sum(space.size for space in spaces) == parameter_space.size
    return spaces


def _read_valuations(valuations: Any, num_entities: int) -> tuple[list[str], list[list[Any]]]:
    """Identify variable names and extract the valuation of every entity (a state or an observation) in the same order."""
    variable_names: list[str] | None = None
    entity_valuations = []
    for entity in range(num_entities):
        valuation = json.loads(str(valuations.to_json(entity)))
        if variable_names is None:
            variable_names = list(valuation.keys())
        entity_valuations.append([valuation[var_name] for var_name in variable_names])

    assert variable_names is not None
    return variable_names, entity_valuations


def get_state_valuations(model: Any) -> tuple[list[str], list[list[Any]]]:
    """Identify variable names and extract state valuation in the same order."""
    assert model.has_state_valuations(), "model has no state valuations"
    return _read_valuations(model.state_valuations, model.nr_states)


def get_observation_valuations(pomdp: Any) -> tuple[list[str], list[list[Any]]]:
    """Identify the variable names of the observation valuations and extract, for every state, the valuation of its observation, as get_state_valuations does
    for the state valuations."""
    assert pomdp.has_observation_valuations(), "POMDP has no observation valuations"
    variable_names, observation_valuations = _read_valuations(pomdp.observation_valuations, pomdp.nr_observations)
    return variable_names, [observation_valuations[observation] for observation in pomdp.observations]


@dataclass(kw_only=True)
class PomdpTreeInfo:
    """What makes a tree over a POMDP an FSC: the observation and the memory node of each state of the MDP the tree reads, and the action and the next node of
    each action label of that MDP."""

    memory_size: int
    # the variable of the memory node, None without memory
    memory_variable: str | None
    state_observation: list[int]
    state_node: list[int]
    label_decision: dict[str, tuple[str, int]]
    # the labels of the actions of each observation
    observation_actions: list[list[str]]
    observation_labels: list[str]
    observation_valuations: list[dict[str, Any]] | None


def _observation_actions(pomdp: Any) -> list[list[str]]:
    observation_actions: list[list[str]] = [[] for _ in range(pomdp.nr_observations)]
    row_groups = pomdp.nondeterministic_choice_indices
    for state in range(pomdp.nr_states):
        actions = observation_actions[pomdp.observations[state]]
        if not actions:
            actions.extend(list(pomdp.choice_labeling.get_labels_of_choice(choice))[0] for choice in range(row_groups[state], row_groups[state + 1]))
    return observation_actions


def pomdp_tree_model(pomdp: Any, memory_size: int) -> tuple[Any, tuple[list[str], list[list[Any]]], PomdpTreeInfo]:
    """The MDP that a tree over the POMDP decides, the valuations its states read, and what makes the tree an FSC of memory_size nodes.

    Without memory it is the MDP of the POMDP, a state reads the valuation of its observation. With memory every state s is unfolded into (s, n) for each node
    n, as for FSC synthesis: (s, n) reads the valuation of the observation of s and mem = n, and a choice of action a that moves to node n' has the label
    "a, mem'=n'".
    """
    if memory_size == 1:
        observation_actions = _observation_actions(pomdp)
        info = PomdpTreeInfo(
            memory_size=1,
            memory_variable=None,
            state_observation=list(pomdp.observations),
            state_node=[0] * pomdp.nr_states,
            label_decision={action: (action, 0) for actions in observation_actions for action in actions},
            observation_actions=observation_actions,
            observation_labels=[pomdp.observation_valuations.to_string(observation) for observation in range(pomdp.nr_observations)],
            observation_valuations=paynt.pomdp._utils.observation_valuations(pomdp),
        )
        # a sub-MDP (Storm's submodel builder) cannot be built from a POMDP
        return paynt.model.model.SubmodelBuilder.pomdp_to_mdp(pomdp), get_observation_valuations(pomdp), info

    # the unfolding of FSC synthesis, which needs the actions of an observation in one order
    pomdp = stormpy.pomdp.make_canonic(pomdp)
    manager = payntbind.synthesis.PomdpManager(pomdp)
    manager.set_global_memory_size(memory_size)
    unfolded = manager.construct_mdp()
    state_prototype, state_memory = manager.state_prototype, manager.state_memory
    row_prototype, row_memory_hole, row_memory_option = manager.row_prototype, manager.row_memory_hole, manager.row_memory_option

    names, observation_valuations = get_observation_valuations(pomdp)
    memory = "mem"
    while memory in names:
        memory += "_"
    valuations = [observation_valuations[prototype] + [node] for prototype, node in zip(state_prototype, state_memory, strict=True)]

    labeling = stormpy.models.ChoiceLabeling(unfolded.nr_choices)
    label_decision: dict[str, tuple[str, int]] = {}
    for choice in range(unfolded.nr_choices):
        [action] = pomdp.choice_labeling.get_labels_of_choice(row_prototype[choice])
        node = row_memory_option[choice] if row_memory_hole[choice] != manager.num_holes else 0
        label = f"{action}, {memory}'={node}"
        if label not in label_decision:
            label_decision[label] = (action, node)
            labeling.add_label(label)
        labeling.add_label_to_choice(label, choice)
    components = stormpy.models.SparseModelComponents(
        transition_matrix=unfolded.transition_matrix, state_labeling=unfolded.labeling, reward_models=unfolded.reward_models
    )
    components.choice_labeling = labeling

    info = PomdpTreeInfo(
        memory_size=memory_size,
        memory_variable=memory,
        state_observation=[pomdp.observations[prototype] for prototype in state_prototype],
        state_node=list(state_memory),
        label_decision=label_decision,
        observation_actions=_observation_actions(pomdp),
        observation_labels=[pomdp.observation_valuations.to_string(observation) for observation in range(pomdp.nr_observations)],
        observation_valuations=paynt.pomdp._utils.observation_valuations(pomdp),
    )
    return stormpy.models.SparseMdp(components), (names + [memory], valuations), info


def _subtree_nodes(node: paynt.dt.decision_tree.DecisionTreeNode) -> list[paynt.dt.decision_tree.DecisionTreeNode]:
    nodes = [node]
    for child in node.child_nodes:
        nodes.extend(_subtree_nodes(child))
    return nodes


def split_memory_first(
    node: paynt.dt.decision_tree.DecisionTreeNode,
    parameter_space: paynt.parameter_space.parameter_space.ParameterSpace,
    memory: int,
    low: int,
    high: int,
    largest: int,
    levels: int,
) -> None:
    """Fix the top levels of the tree under node to split the memory variable (variable memory, of values 0 to largest) in halves, so that each memory node from
    low to high gets a subtree of the same depth below them."""
    if levels == 0:
        # all states of the subtree of a memory node have that node: a split on it would be idle
        for descendant in _subtree_nodes(node):
            if not descendant.is_terminal:
                assert descendant.parameters is not None
                others = [variable for variable in parameter_space.parameter_options(descendant.parameters[0]) if variable != memory]
                if others:
                    parameter_space.parameter_set_options(descendant.parameters[0], others)
        return
    assert node.parameters is not None and node.child_true is not None and node.child_false is not None
    parameter_space.parameter_set_options(node.parameters[0], [memory])
    if low == high:
        # one memory node left: all its states go the same way, and none reaches the other child, whose parameters keep one option
        bound = low if low < largest else low - 1
        parameter_space.parameter_set_options(node.parameters[memory + 1], [bound])
        child, unreached = (node.child_true, node.child_false) if low <= bound else (node.child_false, node.child_true)
        for descendant in _subtree_nodes(unreached):
            assert descendant.parameters is not None
            for parameter in descendant.parameters:
                parameter_space.parameter_set_options(parameter, parameter_space.parameter_options(parameter)[:1])
        split_memory_first(child, parameter_space, memory, low, high, largest, levels - 1)
        return
    middle = (low + high) // 2
    parameter_space.parameter_set_options(node.parameters[memory + 1], [middle])
    split_memory_first(node.child_true, parameter_space, memory, low, middle, largest, levels - 1)
    split_memory_first(node.child_false, parameter_space, memory, middle + 1, high, largest, levels - 1)


def memory_node_trees(tree: paynt.dt.decision_tree.DecisionTree, memory: int, memory_size: int) -> list[paynt.dt.decision_tree.DecisionTree]:
    """The tree of each memory node, in a tree whose top levels split the memory variable (variable memory)."""
    subtrees = []
    for value in range(memory_size):
        node = tree.root
        while not node.is_terminal and node.variable == memory:
            assert node.variable_bound is not None
            child = node.child_true if value <= tree.variables[memory].domain[node.variable_bound] else node.child_false
            assert child is not None
            node = child
        subtrees.append(tree.subtree(node))
    return subtrees


def memory_node_trees_to_string(trees: list[paynt.dt.decision_tree.DecisionTree]) -> str:
    return "".join(f"memory node {node}:\n" + textwrap.indent(tree.to_string(), "  ") for node, tree in enumerate(trees))


def memory_node_trees_to_graphviz(trees: list[paynt.dt.decision_tree.DecisionTree]) -> graphviz.Digraph:
    """The FSC whose memory nodes decide by the trees: a box for each node with its tree, and an arrow from each leaf to the next node."""
    picture = paynt.utils.export.new_picture("finite-state controller with decision trees")
    # an arrow to another tree ends at its box
    picture.attr(compound="true")
    outputs = []
    identifier = 0
    for tree in trees:
        output = tree.copy()
        output.normalize_boolean_variable_nodes_for_output()
        identifier = output.root.assign_identifiers(identifier) + 1
        outputs.append(output)
    picture.node("start", shape="point")
    picture.edge("start", outputs[0].root.graphviz_id, lhead="cluster_0")
    for node, output in enumerate(outputs):
        with picture.subgraph(name=f"cluster_{node}") as box:
            box.attr(label=f"node {node}", style="rounded")
            output.root.to_graphviz(box, output.variables, output.action_labels)
            for leaf in output.collect_terminals():
                assert leaf.action is not None and output.decisions is not None
                label = output.action_labels[leaf.action]
                action, _next_node = output.decisions.get(label, (label, None))
                box.node(leaf.graphviz_id, label=action)
    for node, output in enumerate(outputs):
        for leaf in output.collect_terminals():
            assert leaf.action is not None and output.decisions is not None
            decision = output.decisions.get(output.action_labels[leaf.action])
            # the don't-care action moves to any node
            next_nodes = range(len(outputs)) if decision is None else [decision[1]]
            for next_node in next_nodes:
                box = {} if next_node == node else {"lhead": f"cluster_{next_node}"}
                picture.edge(leaf.graphviz_id, outputs[next_node].root.graphviz_id, style="dashed", constraint="false", **box)
    return picture


def tree_to_fsc(tree: paynt.dt.decision_tree.DecisionTree, info: PomdpTreeInfo, dt_info: DtInfo) -> paynt.pomdp.fsc.FscFactored:
    """The FSC of a tree over a POMDP: in node n and observation z it does what the leaf of the states (s, n) of z does.

    A leaf of the don't-care action, or of an action that z does not have, picks the action and the next node uniformly at random.
    """
    action_labels = sorted({action for actions in info.observation_actions for action in actions})
    action_index = {label: index for index, label in enumerate(action_labels)}
    observation_to_actions = [[action_index[action] for action in actions] for actions in info.observation_actions]

    cells: dict[tuple[int, int], tuple[Any, Any]] = {}
    for state in dt_info.state_is_relevant_bv:
        node, observation = info.state_node[state], info.state_observation[state]
        decision = info.label_decision.get(dt_info.action_labels[tree.leaf_action(dt_info.relevant_state_valuations[state])])
        if decision is not None and decision[0] in info.observation_actions[observation]:
            cells[node, observation] = (action_index[decision[0]], decision[1])
        else:
            actions = observation_to_actions[observation]
            cells[node, observation] = (
                dict.fromkeys(actions, 1 / len(actions)),
                dict.fromkeys(range(info.memory_size), 1 / info.memory_size),
            )

    randomized = any(isinstance(action, dict) for action, _ in cells.values())
    fsc = paynt.pomdp.fsc.FscFactored(info.memory_size, len(observation_to_actions), is_deterministic=not randomized)
    fsc.action_labels = action_labels
    fsc.observation_labels = info.observation_labels
    fsc.observation_valuations = info.observation_valuations
    for node in range(info.memory_size):
        for observation, actions in enumerate(observation_to_actions):
            # the tree decides no state of this observation (one action, or absorbing): its first action
            action, update = cells.get((node, observation), (actions[0], 0))
            if randomized and not isinstance(action, dict):
                action, update = {action: 1.0}, {update: 1.0}
            fsc.action_function[node][observation] = action
            fsc.update_function[node][observation] = update
    fsc.check(observation_to_actions)
    return fsc


def simplify_tree(tree: paynt.dt.decision_tree.DecisionTree | None, info: DtInfo) -> None:
    """Simplify the tree recursively by removing irrelavant leaf nodes."""
    if tree is None:
        return

    relevant_state_valuations = [info.relevant_state_valuations[state] for state in info.state_is_relevant_bv]
    tree.simplify(relevant_state_valuations)

    return


def scheduler_json_to_choices(
    colored_mdp: paynt.colored_mdp.ColoredMdp, scheduler_json: list[Any], discard_unreachable_states: bool = False
) -> tuple[Any, list[Any]]:
    info = cast(DtInfo, colored_mdp.feature_info)
    underlying_mdp = colored_mdp.underlying_mdp
    variable_name, state_valuations = get_state_valuations(underlying_mdp)
    nci = underlying_mdp.nondeterministic_choice_indices.copy()
    assert underlying_mdp.nr_states == len(scheduler_json)
    state_to_choice = paynt.model.model.ModelIndex.empty_scheduler(underlying_mdp)
    for state_decision in scheduler_json:
        valuation = [state_decision["s"][name] for name in variable_name]
        for state, state_valuation in enumerate(state_valuations):  # noqa: B007 -- state used below
            if valuation == state_valuation:
                break
        else:
            raise AssertionError("state valuation not found")

        actions = state_decision["c"]
        assert len(actions) == 1
        action_labels = actions[0]["labels"]
        assert len(action_labels) <= 1
        if len(action_labels) == 0:
            state_to_choice[state] = nci[state]
            continue
        action = info.action_labels.index(action_labels[0])
        # find a choice that executes this action
        for choice in range(nci[state], nci[state + 1]):
            if info.choice_to_action[choice] == action:
                state_to_choice[state] = choice
                break
        else:
            raise AssertionError("action is not available in the state")
    # enable implicit actions
    for state, existing_choice in enumerate(state_to_choice):
        if existing_choice is None:
            logger.warning(f"WARNING: scheduler has no action for state {state}")
            state_to_choice[state] = nci[state]

    if discard_unreachable_states:
        state_to_choice = paynt.model.model.ModelIndex.discard_unreachable_choices(underlying_mdp, colored_mdp.choice_destinations, state_to_choice)

    choices = paynt.model.model.ModelIndex.state_to_choice_to_choices(underlying_mdp, state_to_choice)
    # keep only relevant states
    state_to_choice = [choice if info.state_is_relevant[state] else None for state, choice in enumerate(state_to_choice)]

    scheduler_json_relevant = []
    for state_decision in scheduler_json:
        valuation = [state_decision["s"][name] for name in variable_name]
        for state, state_valuation in enumerate(state_valuations):  # noqa: B007 -- state used below
            if valuation == state_valuation:
                break
        if state_to_choice[state] is None:
            continue
        scheduler_json_relevant.append(state_decision)

    return choices, scheduler_json_relevant


def get_random_choices(colored_mdp: paynt.colored_mdp.ColoredMdp) -> Any:
    """Gets all choices that represent random action, used to compute the value of uniformly random scheduler."""
    info = cast(DtInfo, colored_mdp.feature_info)
    underlying_mdp = colored_mdp.underlying_mdp
    nci = underlying_mdp.nondeterministic_choice_indices.copy()
    state_to_choice = paynt.model.model.ModelIndex.empty_scheduler(underlying_mdp)
    random_action = info.action_labels.index(DONT_CARE_ACTION_LABEL)
    for state in range(underlying_mdp.nr_states):
        for choice in range(nci[state], nci[state + 1]):
            if info.choice_to_action[choice] == random_action:
                state_to_choice[state] = choice
                break
    for state, existing_choice in enumerate(state_to_choice):
        if existing_choice is None:
            state_to_choice[state] = nci[state]

    return paynt.model.model.ModelIndex.state_to_choice_to_choices(underlying_mdp, state_to_choice)


def make_inner_synthesizer(method: str, colored_mdp: paynt.colored_mdp.ColoredMdp, task: paynt.task.SynthesisTask) -> Any:
    """Construct the inner search engine DtSynthesizer runs against one tree unfolding.

    :param method: "ar" (SynthesizerARDt, over ColoringSmt), or another engine of DT_INNER_METHODS, over the tree's ColoringGeneral (see
        paynt.dt.coloring_general)
    """
    paynt.utils.error_handling.require_supported_method(method, DT_INNER_METHODS, "decision-tree synthesis")
    # imported here to avoid mutual top-level imports
    if method == "ar":
        from paynt.dt.synthesizer_ar_dt import SynthesizerARDt

        return SynthesizerARDt(colored_mdp, task)
    from paynt.synthesizer.synthesizer import Synthesizer

    return Synthesizer.for_method(colored_mdp, task, method)
