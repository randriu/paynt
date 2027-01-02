"""Reading the valuations of the states of a sparse model."""

from __future__ import annotations

from typing import Any


def program_variables(model: Any) -> list[Any]:
    """The variables of the program that a model with state valuations was built from, by name.

    The translation of a sketch to JANI adds others: the location of each module, and the rewards, the only ones that are not boolean or integer.
    """
    variables = [variable for variable in model.state_valuations.get_all_variables() if not variable.has_rational_type()]
    return sorted((variable for variable in variables if not variable.name.startswith("_loc_prism2jani_")), key=lambda variable: variable.name)


def state_valuation(model: Any, state: int, variables: list[Any]) -> dict[str, Any]:
    """The values of the given variables in a state, by their names; to_json of the valuations fails in exact mode, if there is a reward among them."""
    return {variable.name: model.state_valuations.get_value(state, variable) for variable in variables}
