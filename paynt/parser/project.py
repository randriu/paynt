"""Finds the files of a project: its model and its properties."""

from __future__ import annotations

import os

import paynt.utils.error_handling

#: what a model file may be called: a sketch with holes, PRISM, JANI, DRN, UMB and Cassandra (the parser tries the formats whatever the name is)
MODEL_EXTENSIONS = (".templ", ".prism", ".nm", ".pm", ".jani", ".drn", ".umb", ".pomdp", ".dpomdp")


def find_files(project: str, sketch: str | None = None, props: str | None = None) -> tuple[str, str]:
    """The paths of the model and of the properties, which may not exist.

    :param project: a folder, or the model file itself
    :param sketch: the name of the model file in the folder; by default sketch.templ, or else the only file with one of the MODEL_EXTENSIONS
    :param props: the name of the properties file in the folder; by default sketch.props, or else the one named like the model, or else the only .props file
    """
    folder = project if os.path.isdir(project) else os.path.dirname(project)
    if sketch is not None:
        sketch_path = os.path.join(project, sketch)
    elif os.path.isdir(project):
        sketch_path = os.path.join(project, _find_model(project))
    else:
        sketch_path = project
    if props is None:
        props = _find_properties(folder, os.path.basename(sketch_path))
    return sketch_path, os.path.join(folder, props)


def files_with_extension(folder: str, extensions: tuple[str, ...]) -> list[str]:
    """The names of the files in the folder with one of the extensions."""
    if not os.path.isdir(folder or "."):
        return []
    return sorted(entry.name for entry in os.scandir(folder or ".") if entry.is_file() and entry.name.endswith(extensions))


def _find_model(folder: str) -> str:
    models = files_with_extension(folder, MODEL_EXTENSIONS)
    if "sketch.templ" in models:
        return "sketch.templ"
    paynt.utils.error_handling.require_one_model(folder, models, MODEL_EXTENSIONS)
    return models[0]


def _find_properties(folder: str, model: str) -> str:
    properties = files_with_extension(folder, (".props",))
    for name in ("sketch.props", os.path.splitext(model)[0] + ".props"):
        if name in properties:
            return name
    return properties[0] if len(properties) == 1 else "sketch.props"
