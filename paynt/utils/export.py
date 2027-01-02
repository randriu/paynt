"""Writing the results of synthesis to files, see paynt.result.Result.export."""

from __future__ import annotations

import json
import logging
import math
import os
from typing import TYPE_CHECKING, Any

import graphviz

if TYPE_CHECKING:
    import paynt.result

logger = logging.getLogger(__name__)


def number(value: Any) -> Any:
    """The value as JSON can hold it: an infinite one and an exact one (a rational) as text."""
    if value is None or isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return str(value)


def valuation_text(valuation: dict[str, Any]) -> str:
    """A valuation of variables in one line, a boolean by its name: "x=2, y=0, !done"."""
    return ", ".join((name if value else f"!{name}") if isinstance(value, bool) else f"{name}={value}" for name, value in valuation.items())


def policy_rules(policy: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
    """A policy of an MDP, the action of each state valuation, as JSON holds it."""
    return [{"state": valuation, "action": action} for valuation, action in policy]


def escaped(text: str) -> str:
    """The text as a part of a label of Graphviz, which gives a meaning to backslashes."""
    return text.replace("\\", "\\\\")


def new_picture(name: str) -> graphviz.Digraph:
    logging.getLogger("graphviz").setLevel(logging.WARNING)
    logging.getLogger("graphviz.sources").setLevel(logging.ERROR)
    return graphviz.Digraph(comment=name)


def export_result(result: paynt.result.Result, filename_base: str) -> list[str]:
    """See paynt.result.Result.export."""
    directory = os.path.dirname(filename_base)
    if directory:
        os.makedirs(directory, exist_ok=True)

    contents = {".json": json.dumps(result.to_json(), indent=2)}
    text = result.to_text()
    if text is not None:
        contents[".txt"] = text
    picture = result.to_graphviz()
    if picture is not None:
        contents[".dot"] = picture.source
    written = []
    for suffix, content in contents.items():
        with open(filename_base + suffix, "w") as file:
            file.write(content)
        written.append(filename_base + suffix)

    if picture is not None:
        try:
            image = picture.pipe(format="png")
        except graphviz.ExecutableNotFound:
            logger.warning(f"no picture {filename_base}.png: it needs the program dot of Graphviz, which is not installed")
        else:
            with open(filename_base + ".png", "wb") as image_file:
                image_file.write(image)
            written.append(filename_base + ".png")
    logger.info(f"exported the result to {', '.join(written)}")
    return written
