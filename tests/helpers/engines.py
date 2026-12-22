"""Every engine on a tiny sketch, its answer compared with the reference of tests/helpers/reference.py."""

from __future__ import annotations

import contextlib
import math
from fractions import Fraction

import paynt.parser.sketch
import paynt.synthesizer.synthesizer
import paynt.synthesizer.synthesizer_ar

from tests.helpers.models import general_colored_mdp
from tests.helpers.reference import Reference

ENGINES = [
    "onebyone",
    "ar",
    "cegis",
    "hybrid",
    "smpmc",
    "onebyone, general",
    "cegis, general",
    "smpmc, general",
    "ar, plain",
    "ar, heuristics",
    "ar, best-first",
    "ar, estimate",
    "ar, eager",
    "ar, binary",
    "ar, balanced",
    "hybrid, plain",
    "hybrid, heuristics",
]
# AR with every search heuristic off (see SynthesizerAR)
PLAIN = {
    "harmonization": False,
    "harmonization_backoff": 0,
    "order_children": False,
    "lazy_pruning": False,
    "search": "dfs",
    "plunge": 0.0,
    "best_first_key": "bound",
    "eager_evaluation": False,
    "binary_split": None,
    "learned_splitter": False,
}
# the search heuristics of AR, each an engine of its own; "ar" alone runs the defaults
SEARCHES = {
    "plain": PLAIN,
    "heuristics": PLAIN | {"harmonization": True, "order_children": True, "lazy_pruning": True},
    "best-first": PLAIN
    | {"harmonization": True, "harmonization_backoff": 4, "order_children": True, "lazy_pruning": True, "search": "best-first", "plunge": 0.5},
    "estimate": PLAIN | {"harmonization": True, "lazy_pruning": True, "search": "best-first", "plunge": 1.0, "best_first_key": "estimate"},
    "eager": PLAIN | {"harmonization": True, "lazy_pruning": True, "search": "best-first", "eager_evaluation": True, "best_first_key": "estimate"},
    "binary": PLAIN
    | {"harmonization": True, "lazy_pruning": True, "search": "best-first", "plunge": 1.0, "eager_evaluation": True, "binary_split": "one-vs-rest"},
    "balanced": PLAIN | {"harmonization": True, "order_children": True, "lazy_pruning": True, "binary_split": "balanced"},
}
# the default model checking precision
PRECISION = 1e-4


def close(a, b):
    return math.isclose(a, b, rel_tol=PRECISION, abs_tol=PRECISION)


def refuses(engine, reference, exact=False):
    """Whether the engine does not support the specification: CEGIS (also in hybrid) a maximized reward, a conditional property or exact mode, SMPMC several
    properties."""
    method = engine.split(",")[0]
    if method in ("cegis", "hybrid"):
        return exact or any((prop.reward and prop.maximizing) or prop.conditional for prop in reference.properties)
    return method == "smpmc" and len(reference.properties) > 1


def wrong_answer(reference, result, relative_error=0, sound=False, exact=False):
    """What is wrong with the result, in a few words, or None if it is right.

    In sound mode, no answer when designs are left undecided is right too, and the optimum may be missed then. In exact mode, the value and the optimum must be
    exact.
    """
    if sound and result.undecided and not result.success:
        return None
    if not reference.feasible:
        return None if not result.success else f"finds {result.assignment}"
    if not result.success:
        return "says infeasible"
    design = reference.design(result.assignment)
    if design is None:
        return f"finds {result.assignment}, which has a deadlock"
    if not reference.admissible(design):
        return f"finds {design}, which is not admissible"
    if reference.optimum is None or (sound and result.undecided):
        return None
    if exact:
        value = Fraction(str(result.value))
        if value != design.values[reference.objective]:
            return f"reports {value} for {design}, whose value is {design.values[reference.objective]}"
        return None if value == reference.optimum else f"finds {design} with {value}, the optimum is {reference.optimum}"
    value, optimum = float(design.values[reference.objective]), float(reference.optimum)
    maximizing = reference.properties[reference.objective].maximizing
    if sound:
        # the value the design is sure to reach (see PropertyResult.guaranteed_value): not better than its value, and at most the precision worse
        shortfall = value - result.value if maximizing else result.value - value
        if not -1e-9 * max(1, abs(value)) <= shortfall <= 2 * PRECISION * max(1, abs(value)):
            return f"reports {result.value:.6g} for {design}, whose value is {value:.6g}"
    elif not close(result.value, value):
        return f"reports {result.value:.6g} for {design}, whose value is {value:.6g}"
    # sound mode certifies the optimum within the width of converged bounds, see Property.above_model_checking_precision
    margin = 2 * PRECISION * max(1, abs(optimum)) if sound else PRECISION
    if maximizing:
        good_enough = value * (1 + relative_error) >= optimum - margin
    else:
        good_enough = value * (1 - relative_error) <= optimum + margin
    return None if good_enough else f"finds {design} with {value:.6g}, the optimum is {optimum:.6g}"


@contextlib.contextmanager
def search(settings):
    saved = {name: getattr(paynt.synthesizer.synthesizer_ar.SynthesizerAR, name) for name in settings}
    for name, value in settings.items():
        setattr(paynt.synthesizer.synthesizer_ar.SynthesizerAR, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(paynt.synthesizer.synthesizer_ar.SynthesizerAR, name, value)


def answer(engine, sketch_path, props_path, reference, relative_error=0, sound=False, exact=False):
    """None if the engine answers right or refuses as it should, else what it does wrong."""
    method, _, variant = engine.partition(", ")
    factory, task = paynt.parser.sketch.Sketch.load_sketch(sketch_path, props_path, relative_error=relative_error, sound=sound, use_exact=exact)
    colored_mdp = factory.build()
    if variant == "general":
        colored_mdp = general_colored_mdp(colored_mdp)
    try:
        with search(SEARCHES.get(variant, {})):
            result = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method).run()
    except Exception as error:
        if isinstance(error, NotImplementedError) and refuses(engine, reference, exact):
            return None
        return f"raises {type(error).__name__}: {str(error).splitlines()[0]}"
    if refuses(engine, reference, exact):
        return "does not refuse"
    return wrong_answer(reference, result, relative_error, sound, exact)


def wrong_answers(sketch_path, properties, directory, relative_error=0, sound=False, exact=False):
    """The engines that answer wrong, with what they do wrong.

    :param directory: where to write the properties file
    :param sound: run them in sound mode
    :param exact: run them in exact mode
    """
    reference = Reference(sketch_path, properties)
    props_path = directory / "case.props"
    props_path.write_text("\n".join(properties) + "\n")
    wrong = {engine: answer(engine, str(sketch_path), str(props_path), reference, relative_error, sound, exact) for engine in ENGINES}
    return {engine: problem for engine, problem in wrong.items() if problem is not None}
