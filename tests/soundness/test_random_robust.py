"""Every engine against the reference on small random sketches with universally quantified parameters (robust synthesis, see paynt.synthesizer.forall).

A design fixes the other parameters; it is admissible if every member (a value of the universally quantified ones) is a design of the reference that satisfies
the constraints and has a valid value, and its value is the worst over them. PAYNT_RANDOM_SKETCHES and PAYNT_RANDOM_FIRST_SEED as in test_random_sketches.py.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

import paynt.parser.sketch
import paynt.synthesizer.synthesizer
import paynt.utils.error_handling

from tests.helpers.reference import Reference
from tests.helpers.storm_bugs import xfail_random_path
from tests.soundness.test_random_sketches import FIRST_SEED, SKETCHES, as_decimal, random_sketch, threshold

ENGINES = ["onebyone", "ar", "cegis", "hybrid", "smpmc"]


def random_robust_specification(rng, sketch_path):
    path = rng.choice(['F "goal"', '!"avoid" U "goal"'])
    xfail_random_path(path)
    probabilities = [design.values[0] for design in Reference(sketch_path, [f"P=? [{path}]"]).designs] or [Fraction(0)]
    costs = [design.values[0] for design in Reference(sketch_path, ['R{"cost"}=? [F "goal"]']).designs]
    finite_costs = [cost for cost in costs if cost != math.inf] or [Fraction(0)]
    probability = f"P{rng.choice(['>=', '<='])}{as_decimal(threshold(rng, probabilities))} [{path}]"
    cost = f'R{{"cost"}}{rng.choice(["<=", ">="])}{as_decimal(threshold(rng, finite_costs))} [F "goal"]'
    objective = rng.choice([f"Pmax=? [{path}]", f"Pmin=? [{path}]", 'R{"cost"}min=? [F "goal"]', 'R{"cost"}max=? [F "goal"]'])
    return rng.choice([[probability], [cost], [objective], [probability, objective]])


def robust_designs(reference, hole_options, forall):
    """The robust designs, by their options of the existential holes, each with its worst value of the objective (None without one)."""
    num_members = math.prod(len(hole_options[hole]) for hole in forall)
    groups = {}
    for design in reference.designs:
        groups.setdefault(tuple((hole, option) for hole, option in design.options if hole not in forall), []).append(design)
    robust = {}
    for key, members in groups.items():
        # a member that is skipped is not a design of the reference
        if len(members) != num_members or not all(reference.admissible(member) for member in members):
            continue
        if reference.objective is None:
            robust[key] = None
            continue
        values = [member.values[reference.objective] for member in members]
        robust[key] = min(values) if reference.properties[reference.objective].maximizing else max(values)
    return robust


def wrong_answer(robust, maximizing, result, forall):
    if not robust:
        return None if not result.success else f"finds {result.assignment}, no design is robust"
    if not result.success:
        return "says infeasible"
    assignment = result.assignment
    key = tuple(
        (assignment.parameter_name(parameter), assignment.parameter_to_option_labels[parameter][assignment.parameter_options(parameter)[0]])
        for parameter in range(assignment.num_parameters)
        if assignment.parameter_name(parameter) not in forall
    )
    match = [design for design in robust if [(hole, int(option)) for hole, option in design] == [(hole, int(option)) for hole, option in key]]
    if not match:
        return f"finds {assignment}, which is not robust"
    worst = robust[match[0]]
    if worst is None:
        return None
    optimum = (max if maximizing else min)(robust.values())
    if not math.isclose(result.value, float(worst), rel_tol=1e-3, abs_tol=1e-3):
        return f"reports {result.value} for {assignment}, whose worst case is {float(worst)}"
    if not math.isclose(float(worst), float(optimum), rel_tol=1e-3, abs_tol=1e-3):
        return f"finds {assignment} with {float(worst)}, the optimum is {float(optimum)}"
    return None


@pytest.mark.parametrize("seed", range(FIRST_SEED, FIRST_SEED + SKETCHES))
def test_every_engine_gives_the_robust_reference_answer(seed, tmp_path):
    rng = random.Random(seed)
    sketch_path = tmp_path / "sketch.templ"
    sketch_text = random_sketch(rng)
    sketch_path.write_text(sketch_text)
    hole_options = {line.split()[2]: line.split("{")[1].split("}")[0] for line in sketch_text.splitlines() if line.startswith("hole")}
    hole_options = {hole: range(int(options.split("..")[0]), int(options.split("..")[1]) + 1) for hole, options in hole_options.items()}
    forall = sorted(rng.sample(sorted(hole_options), rng.randint(1, len(hole_options))))
    properties = random_robust_specification(rng, sketch_path)
    reference = Reference(sketch_path, properties)
    robust = robust_designs(reference, hole_options, forall)
    maximizing = reference.objective is not None and reference.properties[reference.objective].maximizing
    wrong = {}
    for engine in ENGINES:
        factory, task = paynt.parser.sketch.Sketch.load_sketch(str(sketch_path), "unused", properties=";".join(properties))
        task.forall_pattern = "^(" + "|".join(forall) + ")$"
        try:
            result = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, engine).run()
        except paynt.utils.error_handling.PayntError:
            # CEGIS (also in hybrid) refuses a maximized reward, SMPMC several properties
            assert engine in ("cegis", "hybrid") or (engine == "smpmc" and len(properties) > 1)
            continue
        answer = wrong_answer(robust, maximizing, result, forall)
        if answer is not None:
            wrong[engine] = answer
    assert not wrong, f"{wrong}\n{properties}, universally quantified: {forall}\n{sketch_text}"
