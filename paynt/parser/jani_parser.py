from __future__ import annotations

from typing import Any

import stormpy
import payntbind

import paynt.model.model_builder
import paynt.parameter_space.parameter_space
import paynt.parser.jani
import paynt.specification.property
import paynt.utils.error_handling
from paynt.parser.prism_parser import PrismParser

import json

import logging

logger = logging.getLogger(__name__)


MODEL_TYPES = {stormpy.io.JaniModelType.DTMC: "DTMC", stormpy.io.JaniModelType.MDP: "MDP"}


class JaniParser:
    """A JANI sketch: a JANI model whose undefined constants are the holes.

    The options of a hole are the values of its constant's type: every integer from the lower to the upper bound of a bounded integer, or both truth values
    of a Boolean. The model may use the JANI functions extension. The properties of the JANI file are not read: as for a PRISM sketch, the specification
    is the properties file or text, over the variables of the model.
    """

    @classmethod
    def read_jani(
        cls, sketch_path: str, properties_path: str | None, relative_error: float, use_exact: bool = False, properties: str | None = None
    ) -> tuple[str, Any, paynt.specification.property.Specification, paynt.parameter_space.parameter_space.ParameterSpace | None, Any, Any]:
        """(model type, underlying MDP, specification, parameter space, coloring, unfolder) of the JANI sketch; the last three are None without holes.

        Raises SyntaxError if the file is not JANI, and InvalidInputError if an undefined constant has no finite type or the model is neither a DTMC nor an
        MDP.
        """
        try:
            with open(sketch_path) as file:
                document = json.load(file)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SyntaxError(f"not a JANI file: {e}") from e
        if not isinstance(document, dict) or "jani-version" not in document:
            raise SyntaxError("not a JANI file: no jani-version")

        with paynt.utils.error_handling.storm_parse_error():
            jani, _ = stormpy.parse_jani_model(sketch_path)
        if jani.model_type not in MODEL_TYPES:
            raise paynt.utils.error_handling.InvalidInputError(f"a JANI sketch must be a DTMC or an MDP, not a {jani.model_type}")
        model_type = MODEL_TYPES[jani.model_type]
        # the unfolder substitutes the options into the edges, and Storm cannot substitute into a call of a function
        jani.substitute_functions()

        specification = PrismParser.parse_specification(properties_path, relative_error, jani, use_exact=use_exact, properties=properties)
        holes = JaniParser.holes(document, jani)
        if not holes:
            return (
                model_type,
                paynt.model.model_builder.ModelBuilder.from_jani(jani, specification, use_exact, choice_labels=True),
                specification,
                None,
                None,
                None,
            )

        logger.info("processing holes...")
        parameter_space = paynt.parameter_space.parameter_space.ParameterSpace()
        parameter_expressions = []
        expression_parser = stormpy.expressions.ExpressionParser(jani.expression_manager)
        expression_parser.set_identifier_mapping({})
        for name, options in holes.items():
            parameter_space.add_parameter(name, options)
            parameter_expressions.append([expression_parser.parse_from_string(option) for option in options])

        jani_unfolder = paynt.parser.jani.JaniUnfolder(jani, parameter_expressions, specification, parameter_space, use_exact=use_exact)
        underlying_mdp = jani_unfolder.underlying_mdp
        coloring = payntbind.synthesis.Coloring(
            parameter_space.native, underlying_mdp.nondeterministic_choice_indices, jani_unfolder.choice_to_parameter_options
        )
        underlying_mdp = payntbind.synthesis.addChoiceLabelsFromJani(underlying_mdp)
        return model_type, underlying_mdp, jani_unfolder.specification, parameter_space, coloring, jani_unfolder

    @staticmethod
    def holes(document: dict[str, Any], jani: Any) -> dict[str, list[str]]:
        """{hole: its options}, one hole per undefined constant of the JANI document, in the order of jani's constants.

        Raises InvalidInputError for an undefined constant whose type is not a bounded integer with constant bounds or a Boolean.
        """
        declared = {constant["name"]: constant["type"] for constant in document.get("constants", []) if "value" not in constant}
        holes = {}
        for constant in jani.constants:
            if constant.defined:
                continue
            kind = declared.get(constant.name)
            if kind == "bool":
                holes[constant.name] = ["false", "true"]
                continue
            if isinstance(kind, dict) and kind.get("kind") == "bounded" and kind.get("base") == "int":
                low, high = kind.get("lower-bound"), kind.get("upper-bound")
                if isinstance(low, int) and isinstance(high, int) and low <= high:
                    holes[constant.name] = [str(value) for value in range(low, high + 1)]
                    continue
            raise paynt.utils.error_handling.InvalidInputError(
                f"the undefined constant {constant.name} of the JANI sketch is a hole, so its type must be bool or an int with constant bounds, "
                f"which give its options; it is {json.dumps(kind)}"
            )
        return holes
