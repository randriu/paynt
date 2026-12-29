"""The API: the synthesizer each kind of model gets (decision trees with SMPMC: tests/dt/test_smpmc_inner_engine.py), and problems made and solved with it."""

import os
import threading

import pytest
import stormpy
import z3

import paynt
import paynt.api
import paynt.dt
import paynt.dt.dtnest
import paynt.mdp_family
import paynt.pomdp
import paynt.synthesizer.smpmc
import paynt.synthesizer.synthesizer_ar
import paynt.synthesizer.synthesizer_ar_robust
import paynt.synthesizer.synthesizer_cegis
import paynt.synthesizer.synthesizer_hybrid
import paynt.synthesizer.synthesizer_onebyone
import paynt.utils.timer

from paynt.examples import paynt_models_dir
from tests.helpers.models import get_sketch_paths, load_sketch

CASES = [
    ("tests/smpmc-tiny", "sketch.templ", "cegis", False, False, paynt.synthesizer.synthesizer_cegis.SynthesizerCEGIS),
    ("tests/pomdp-maze", "sketch.templ", "ar", True, False, paynt.pomdp.PomdpSynthesizer),
    ("tests/decpomdp-dectiger", "dectiger.dpomdp", "ar", True, False, paynt.pomdp.decpomdp.DecPomdpSynthesizer),
    ("tests/posmg-test-game", "sketch.templ", "ar", True, False, paynt.pomdp.posmg.PosmgSynthesizer),
    ("tests/mdp-family-rocks-4-2", "sketch.templ", "onebyone", False, False, paynt.synthesizer.synthesizer_onebyone.SynthesizerOneByOne),
    ("tests/mdp-family-rocks-4-2", "sketch.templ", "ar", False, False, paynt.synthesizer.synthesizer_ar_robust.SynthesizerARRobust),
    ("tests/dt-orchard", "sketch.templ", "ar", False, False, paynt.dt.DtSynthesizer),
    ("tests/dt-orchard", "sketch.templ", "ar", False, True, paynt.dt.dtnest.DtNest),
]


@pytest.mark.parametrize(("project", "sketch_name", "method", "fsc_synthesis", "dtnest", "expected"), CASES)
def test_each_kind_of_model_gets_its_synthesizer(project, sketch_name, method, fsc_synthesis, dtnest, expected):
    factory, task = load_sketch(project, sketch_name=sketch_name)
    synthesizer = paynt.api.get_synthesizer(factory, task, method, fsc_synthesis=fsc_synthesis, dtnest=dtnest)
    assert type(synthesizer) is expected
    assert synthesizer.task is task


def test_a_pomdp_family_has_nothing_to_synthesize():
    factory, task = load_sketch("tests/pomdp-family-avoid-smaller")
    with pytest.raises(SystemExit) as exit:
        paynt.api.get_synthesizer(factory, task, "ar")
    assert exit.value.code == 0


def test_a_family_gets_the_policy_tree_when_asked():
    factory, task = load_sketch("tests/mdp-family-rocks-4-2")
    assert type(paynt.api.get_synthesizer(factory, task, policy_tree=True)) is paynt.mdp_family.PolicyTreeSynthesizer


def test_a_family_gets_one_policy_for_every_environment():
    factory, task = load_sketch("tests/mdp-family-rocks-4-2")
    synthesizer = paynt.api.get_synthesizer(factory, task)
    assert type(synthesizer) is paynt.synthesizer.synthesizer_ar_robust.SynthesizerARRobust
    assert synthesizer.colored_mdp.forall_parameters == [0, 1, 2, 3]


ENGINE_TYPES = {
    "onebyone": paynt.synthesizer.synthesizer_onebyone.SynthesizerOneByOne,
    "ar": paynt.synthesizer.synthesizer_ar.SynthesizerAR,
    "cegis": paynt.synthesizer.synthesizer_cegis.SynthesizerCEGIS,
    "hybrid": paynt.synthesizer.synthesizer_hybrid.SynthesizerHybrid,
    "smpmc": paynt.synthesizer.smpmc.SynthesizerSMPMC,
}


@pytest.mark.parametrize("project", ["tests/pomdp-maze", "tests/posmg-test-game"])
@pytest.mark.parametrize("method", ENGINE_TYPES)
def test_fsc_synthesis_runs_every_engine(project, method):
    factory, task = load_sketch(project)
    synthesizer = paynt.api.get_synthesizer(factory, task, method, fsc_synthesis=True)
    assert type(synthesizer.synthesizer(synthesizer.colored_mdp, task)) is ENGINE_TYPES[method]


@pytest.mark.parametrize("method", ["onebyone", "cegis", "hybrid", "smpmc"])
def test_saynt_runs_ar_only(method):
    import paynt.pomdp.saynt

    factory, task = load_sketch("tests/pomdp-maze")
    with pytest.raises(ValueError, match="SAYNT"):
        paynt.api.get_synthesizer(factory, task, method, fsc_synthesis=True, storm_control=paynt.pomdp.saynt.StormPOMDPControl())


def folder(project):
    return os.path.join(paynt_models_dir, "tests", project)


def test_a_problem_can_be_solved_again_after_another_one_is_loaded():
    """The models of one are checked in exact arithmetic, those of the other are not."""
    problem = paynt.load(folder("mdp-family-correlated"))
    exact = paynt.load(folder("mdp-family-correlated"), exact=True)
    assert exact.kind == problem.kind == "family"
    for _ in range(2):
        assert paynt.synthesize(problem).value == pytest.approx(0.45)
        assert paynt.synthesize(exact, engine="smpmc").value == stormpy.Rational("9/20")


def test_the_options_of_a_problem_reach_its_task():
    assert paynt.synthesize(paynt.load(folder("dt-fsc"))).value == pytest.approx(0.5)
    assert paynt.synthesize(paynt.load(folder("dt-fsc"), memory_size=2)).value == pytest.approx(1)
    assert paynt.synthesize(paynt.load(folder("dt-fsc"), tree_depth=2, memory_size=2)).node_trees is None
    trees = paynt.load(folder("dt-fsc"), tree_depth=1, memory_size=2, fsc_with_trees=True)
    assert trees.kind == "dt_pomdp"
    assert paynt.synthesize(trees).value == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("project", "options", "message"),
    [
        ("dt-maze", {"tree_dept": 1}, "no option 'tree_dept'"),
        ("dt-maze", {"timeout": 1}, "no option 'timeout'"),
        ("time-energy", {"tree_depth": 1}, "no option 'tree_depth' for a Markov chain sketch"),
        ("no-such-model", {}, "does not exist"),
    ],
)
def test_wrong_input_is_refused(project, options, message):
    with pytest.raises(ValueError, match=message):
        paynt.load(folder(project), **options)


def test_a_family_of_pomdps_is_refused():
    with pytest.raises(NotImplementedError, match="family of POMDPs"):
        paynt.synthesize(paynt.load(folder("pomdp-family-avoid-smaller")))


def test_a_model_of_stormpy_is_solved_as_its_sketch():
    pomdp = paynt.build_model(get_sketch_paths("tests/dt-fsc")[0])
    assert paynt.synthesize(paynt.from_model(pomdp, 'Pmax=? [F "goal"]', memory_size=2)).value == pytest.approx(1)
    assert paynt.synthesize(paynt.from_model(pomdp, 'Pmax=? [F "goal"]', tree_depth=2, memory_size=2)).value == pytest.approx(1)


def test_a_model_without_what_a_problem_reads_is_refused():
    program = stormpy.parse_prism_program(get_sketch_paths("tests/time-energy", "tree.templ")[0])
    options = stormpy.BuilderOptions()
    options.set_build_all_labels(True)
    options.set_build_all_reward_models(True)
    energy = 'R{"energy"}min=? [F "arrived"]'
    with pytest.raises(ValueError, match="no labels to name their actions"):
        paynt.from_model(stormpy.build_model(program, options=options), energy)
    options.set_build_choice_labels(True)
    with pytest.raises(ValueError, match="no state valuations"):
        paynt.from_model(stormpy.build_model(program, options=options), energy)


SPEEDS = ["fast", "medium", "slow"]
FAST_TRIP = 'R{"time"}<=4 [F "arrived"]; R{"energy"}min=? [F "arrived"]'


@pytest.fixture
def trip():
    """The MDP of the trips of time-energy: any speed in stage s=0 and in stage s=1."""
    return paynt.build_model(get_sketch_paths("tests/time-energy", "tree.templ")[0])


def test_a_coloring_by_the_names_of_actions(trip):
    space = paynt.ParameterSpace()
    space.add_parameter("first", SPEEDS)
    space.add_parameter("second", SPEEDS)
    builder = paynt.ColoringBuilder.for_model(trip, space)
    for stage, name in enumerate(["first", "second"]):
        for speed in SPEEDS:
            builder.color(builder.choices(speed, s=stage), builder.option_is(name, speed))
    problem = paynt.from_coloring(trip, space, builder.build(), FAST_TRIP)
    # a standard coloring, which AR can search
    result = paynt.synthesize(problem, engine="ar")
    assert result.value == pytest.approx(4)
    assert sorted(result.assignment.to_dict().values()) in [["fast", "slow"], ["medium", "medium"]]


def test_a_coloring_by_the_values_of_variables_and_parameters(trip):
    """Fast up to a stage and slow from there on: the values of the parameter are not the indices of its options."""
    space = paynt.ParameterSpace()
    space.add_parameter("stage", [5, 1, 0])
    builder = paynt.ColoringBuilder.for_model(trip, space)
    builder.color(builder.choices("fast"), builder.state_variable("s") < builder.parameter("stage"))
    builder.color(builder.choices("slow"), builder.state_variable("s") >= builder.parameter("stage"))
    builder.color(builder.choices("medium"), z3.BoolVal(False))
    problem = paynt.from_coloring(trip, space, builder.build(), FAST_TRIP)
    result = paynt.synthesize(problem, engine="cegis")
    assert result.assignment.to_dict() == {"stage": 1}
    assert result.value == pytest.approx(4)


def test_wrong_names_in_a_coloring_are_refused(trip):
    space = paynt.ParameterSpace()
    space.add_parameter("first", SPEEDS)
    builder = paynt.ColoringBuilder.for_model(trip, space)
    wrong = [
        (lambda: builder.choices("walk"), "no choice has the action 'walk'"),
        (lambda: builder.choices("fast", t=0), "no state variable 't'"),
        (lambda: builder.option_is("first", "walk"), "no option 'walk'"),
        (lambda: builder.option_is("third", "fast"), "no parameters have the name 'third'"),
        (lambda: builder.parameter("first"), "not integers"),
    ]
    for call, message in wrong:
        with pytest.raises(ValueError, match=message):
            call()


def test_a_synthesis_stops_at_its_time_limit():
    result = paynt.synthesize(paynt.load(folder("dt-fsc")), fsc_synthesis=True, timeout=1)
    assert result.stopped_by == "the time limit"
    assert result.value == pytest.approx(1)


def test_the_time_limit_of_a_synthesis_ends_with_it(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
    paynt.synthesize(paynt.load(folder("dt-maze"), tree_depth=0), timeout=60)
    assert paynt.utils.timer.GlobalTimer.time_remaining() is None


def test_a_synthesis_runs_outside_the_main_thread():
    problem, values = paynt.load(folder("mdp-family-correlated")), []
    thread = threading.Thread(target=lambda: values.append(paynt.synthesize(problem).value))
    thread.start()
    thread.join()
    assert values == [pytest.approx(0.45)]
