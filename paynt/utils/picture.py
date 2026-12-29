"""Pictures of the model of a problem, see paynt.api.Problem.to_graphviz."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

import paynt.model.valuations
import paynt.utils.error_handling
import paynt.utils.export

if TYPE_CHECKING:
    import graphviz

    import paynt.api
    import paynt.colored_mdp
    import paynt.parameter_space.parameter_space

COLOR_OF_PARAMETERS = "#257de0"
COLOR_OF_SOLUTION = "#257de0"
COLOR_OF_REST = "#c4c4c4"
# the states of a POMDP with the same observation, if there are several
COLORS_OF_OBSERVATIONS = ["#cfe2fa", "#fcd9c5", "#c2ede2", "#fbe5b3", "#fadbe7", "#c9e6cc", "#d9d1f7", "#f9cfcf"]


def problem_picture(problem: paynt.api.Problem, assignment: paynt.parameter_space.parameter_space.ParameterSpace | None, others: bool) -> graphviz.Digraph:
    """See paynt.api.Problem.to_graphviz."""
    factory = problem.factory
    if problem.kind in ("dt", "dt_pomdp", "pomdp"):
        paynt.utils.error_handling.require_no_assignment_to_draw(assignment, problem.kind)
        return model_picture(factory.pomdp if problem.kind == "pomdp" else factory.underlying_mdp)
    colored_mdp = factory.build()
    enabled = None if assignment is None else colored_mdp.coloring.selectCompatibleChoices(assignment.native)
    return model_picture(colored_mdp.underlying_mdp, choice_color_names(colored_mdp), enabled, others)


def choice_color_names(colored_mdp: paynt.colored_mdp.ColoredMdp) -> list[str] | None:
    """The color of each choice by the names of the parameters and their options: "first=slow, wait=2"; None for a general coloring, whose colors are
    formulas."""
    if colored_mdp.has_general_coloring:
        return None
    space = colored_mdp.parameter_space
    return [
        ", ".join(f"{space.parameter_to_name[parameter]}={space.parameter_to_option_labels[parameter][option]}" for parameter, option in color)
        for color in colored_mdp.choice_colors()
    ]


def _reached(model: Any, choices: list[list[int]]) -> set[int]:
    """The states that the choices given for each state reach."""
    reached = set(model.initial_states)
    stack = list(reached)
    while stack:
        for choice in choices[stack.pop()]:
            for entry in model.transition_matrix.get_row(choice):
                if entry.value != 0 and entry.column not in reached:
                    reached.add(entry.column)
                    stack.append(entry.column)
    return reached


def _observation_fills(model: Any) -> dict[int, str]:
    """A fill color for each state of a POMDP that shares its observation with another one."""
    if not model.is_partially_observable:
        return {}
    observations = list(model.observations)
    shared = [observation for observation in dict.fromkeys(observations) if observations.count(observation) > 1]
    if len(shared) > len(COLORS_OF_OBSERVATIONS):
        return {}
    fills = dict(zip(shared, COLORS_OF_OBSERVATIONS, strict=False))
    return {state: fills[observation] for state, observation in enumerate(observations) if observation in fills}


def _state_labels(model: Any) -> list[set[str]]:
    return [set(model.labeling.get_labels_of_state(state)) - {"init", "deadlock"} for state in range(model.nr_states)]


def _valuations(model: Any, labels: list[set[str]]) -> list[dict[str, Any]]:
    """The values of the variables in each state, without those that only repeat a label."""
    if not model.has_state_valuations():
        return [{} for _ in labels]
    variables = paynt.model.valuations.program_variables(model)
    valuations = [paynt.model.valuations.state_valuation(model, state, variables) for state in range(model.nr_states)]
    repeated = {name for name in valuations[0] if all(valuation[name] is (name in labels[state]) for state, valuation in enumerate(valuations))}
    return [{name: value for name, value in valuation.items() if name not in repeated} for valuation in valuations]


def model_picture(model: Any, color_names: list[str] | None = None, enabled: Any = None, others: bool = True) -> graphviz.Digraph:
    """A sparse model as a graph: a choice with several successors is a dot, a labelled state has two circles.

    :param color_names: the color of each choice, written below its action
    :param enabled: a mask of choices to highlight, with the states that they reach
    :param others: whether to draw the other choices too, in gray
    """
    from paynt.colored_mdp import ColoredMdp
    from paynt.dt._utils import DONT_CARE_ACTION_LABEL

    rows = model.transition_matrix
    choices = [list(range(rows.get_row_group_start(state), rows.get_row_group_end(state))) for state in range(model.nr_states)]
    # a POSMG has no choice labels
    labels = [set(model.choice_labeling.get_labels_of_choice(choice)) if model.has_choice_labeling() else set() for choice in range(model.nr_choices)]
    # added by PAYNT
    choices = [[choice for choice in row if DONT_CARE_ACTION_LABEL not in labels[choice]] for row in choices]
    highlighted = [[choice for choice in row if enabled is None or enabled.get(choice)] for row in choices]
    reached = _reached(model, highlighted)
    drawn = _reached(model, choices) if others else reached
    paynt.utils.error_handling.require_few_states_to_draw(len(drawn))

    fills = _observation_fills(model)
    state_labels = _state_labels(model)
    valuations = _valuations(model, state_labels)
    picture = paynt.utils.export.new_picture("model")
    picture.attr(ranksep="0.3", nodesep="0.2")
    picture.attr("node", fontsize="11")
    picture.attr("edge", fontsize="11", arrowsize="0.7")
    for number, state in enumerate(model.initial_states):
        picture.node(f"start{number}", shape="point")
        picture.edge(f"start{number}", str(state))
    for state in sorted(drawn):
        lines = [html.escape(paynt.utils.export.valuation_text({name: value})) for name, value in valuations[state].items()] or [str(state)]
        label = "<" + "<br/>".join(lines + [f"<i>{html.escape(name)}</i>" for name in sorted(state_labels[state])]) + ">"
        style = {} if state in reached else {"color": COLOR_OF_REST, "fontcolor": COLOR_OF_REST}
        if state in fills:
            style |= {"style": "filled", "fillcolor": fills[state]}
        picture.node(str(state), label=label, shape="ellipse", peripheries="2" if state_labels[state] else "1", **style)
        for choice in choices[state]:
            is_highlighted = state in reached and choice in highlighted[state]
            if not is_highlighted and not others:
                continue
            style = {} if is_highlighted else {"color": COLOR_OF_REST, "fontcolor": COLOR_OF_REST}
            if is_highlighted and enabled is not None and others:
                style = {"color": COLOR_OF_SOLUTION, "penwidth": "2"}
            text = [html.escape(name) for name in sorted(labels[choice] - {ColoredMdp.EMPTY_LABEL})]
            if color_names is not None and color_names[choice]:
                color = COLOR_OF_PARAMETERS if is_highlighted else COLOR_OF_REST
                text.append(f'<font color="{color}" point-size="10">{html.escape(color_names[choice])}</font>')
            edge = {"label": "<" + "<br/>".join(text) + ">"} if text else {}
            successors = [(entry.column, entry.value) for entry in rows.get_row(choice)]
            successors = [(column, value) for column, value in successors if value != 0]
            if len(successors) == 1:
                picture.edge(str(state), str(successors[0][0]), **edge, **style)
                continue
            picture.node(f"choice{choice}", shape="point", width="0.06", **style)
            picture.edge(str(state), f"choice{choice}", arrowhead="none", **edge, **style)
            for column, value in successors:
                probability = f"{value:.4g}" if isinstance(value, float) else str(value)
                picture.edge(f"choice{choice}", str(column), label=probability, **style)
    return picture
