import os
import shutil
from fractions import Fraction

import pytest
import stormpy

import paynt.colored_mdp
import paynt.dt
import paynt.mdp_family
import paynt.mdp_family.pomdp
import paynt.parser.sketch as sketch
import paynt.pomdp
import paynt.pomdp.decpomdp
import paynt.pomdp.posmg
from paynt.parser.drn_parser import DrnParser
from paynt.utils.error_handling import InvalidInputError, PayntError, UnsupportedError

from paynt.examples import paynt_models_dir

from tests.helpers.models import get_sketch_paths, load_sketch


class TestSketch:
    def test_a_dtmc_sketch_gives_a_generic_colored_mdp(self):
        sketch_path, props_path = get_sketch_paths("tests/generic-maze")
        colored_mdp_factory, task = sketch.Sketch.load_sketch(sketch_path, props_path)
        colored_mdp = colored_mdp_factory.colored_mdp
        assert isinstance(colored_mdp_factory, paynt.colored_mdp.IdentityColoredMdpFactory)
        assert type(colored_mdp) is paynt.colored_mdp.ColoredMdp
        assert colored_mdp.feature_kind == "generic"
        assert colored_mdp.underlying_mdp.nr_states == 183

    @pytest.mark.parametrize(
        ("project", "factory_class"),
        [
            ("dt_orchard", paynt.dt.DtColoredMdpFactory),
            ("mdp_family_avoid_8_2_easy", paynt.mdp_family.MdpFamilyColoredMdpFactory),
            ("pomdp_family_avoid_smaller", paynt.mdp_family.pomdp.PomdpFamilyColoredMdpFactory),
            ("pomdp_maze", paynt.pomdp.PomdpColoredMdpFactory),
            ("decpomdp_dectiger", paynt.pomdp.decpomdp.DecPomdpColoredMdpFactory),
            ("posmg_mec_test", paynt.pomdp.posmg.PosmgColoredMdpFactory),
        ],
    )
    def test_any_other_sketch_gives_a_factory_that_builds_only_when_asked(self, request, project, factory_class):
        factory = request.getfixturevalue(project).factory
        assert type(factory) is factory_class
        assert not hasattr(factory, "colored_mdp")
        assert not hasattr(factory, "current_memory_size")

    @pytest.mark.parametrize(("task_kwargs", "factory_class"), [({}, paynt.pomdp.PomdpColoredMdpFactory), ({"tree_depth": 0}, paynt.dt.DtColoredMdpFactory)])
    def test_a_pomdp_gives_a_tree_factory_when_a_tree_depth_is_given(self, task_kwargs, factory_class):
        factory, _task = load_sketch("tests/dt-pomdp", task_kwargs=task_kwargs)
        assert type(factory) is factory_class

    @pytest.mark.parametrize(
        ("project", "sketch_name", "kind"), [("tests/posmg-test-game", "sketch.templ", "POSMGs"), ("tests/decpomdp-dectiger", "dectiger.dpomdp", "Dec-POMDPs")]
    )
    def test_a_game_or_a_decpomdp_refuses_a_tree_depth(self, project, sketch_name, kind):
        with pytest.raises(UnsupportedError, match=kind):
            load_sketch(project, sketch_name=sketch_name, task_kwargs={"tree_depth": 1})


def test_a_cassandra_model_without_properties_keeps_the_relative_error():
    # dectiger has no properties file, so its discounted reward becomes the objective
    _, task = load_sketch("tests/decpomdp-dectiger", sketch_name="dectiger.dpomdp", relative_error=0.1)
    assert task.specification.optimality.epsilon == 0.1


RANGES = """dtmc

hole int A in {0..6:2};
hole double P in {0.1..0.5:0.2};
hole int B in {1..3};

module m
    s : [0..2] init 0;
    [go] s=0 -> P : (s'=1) + 1-P : (s'=2);
    [] s>0 -> true;
endmodule

label "goal" = s=1;

rewards "cost"
    [go] true : A+B;
endrewards
"""

OBSERVABLES_BLOCK = "observables\n    o\nendobservables"
OBSERVABLES = f"""pomdp

{OBSERVABLES_BLOCK}

module m
    s : [0..2] init 0;
    o : [0..1] init 0;
    [a] s=0 -> 0.5 : (s'=1) & (o'=1) + 0.5 : (s'=2) & (o'=1);
    [b] s=0 -> (s'=2) & (o'=1);
    [a] s>0 -> true;
    [b] s>0 -> true;
endmodule

label "goal" = s=1;
"""


def test_a_text_sketch_is_not_opened_as_a_umb_archive(capfd):
    load_sketch("tests/dt-maze")
    assert "ArchiveReader" not in capfd.readouterr().out


def test_a_text_file_may_be_cut_inside_a_character(tmp_path):
    (tmp_path / "sketch.templ").write_text("a" * 4095 + "é", encoding="utf-8")
    assert sketch._is_text_file(str(tmp_path / "sketch.templ"))


def load_text(tmp_path, text):
    (tmp_path / "sketch.templ").write_text(text)
    (tmp_path / "sketch.props").write_text('P>=0.2 [F "goal"]\n')
    return sketch.Sketch.load_sketch(str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"))


class TestHoleOptions:
    def test_ranges_with_a_step_and_decimal_ranges_give_every_option(self, tmp_path):
        space = load_text(tmp_path, RANGES)[0].build().parameter_space
        options = {space.parameter_name(parameter): [Fraction(label) for label in space.parameter_to_option_labels[parameter]] for parameter in range(3)}
        assert options == {"A": [0, 2, 4, 6], "P": [Fraction(1, 10), Fraction(3, 10), Fraction(1, 2)], "B": [1, 2, 3]}


@pytest.mark.parametrize(
    "block", ["observables\n    o\nendobservables", "observables o endobservables", "  observables // the observable\n    o // and not s\n  endobservables"]
)
def test_an_observables_block_makes_the_observations(tmp_path, block):
    """The observable o is 0 in the initial state and 1 everywhere else."""
    pomdp = load_text(tmp_path, OBSERVABLES.replace(OBSERVABLES_BLOCK, block))[0].pomdp
    assert pomdp.nr_observations == 2
    assert pomdp.observations[1] == pomdp.observations[2] != pomdp.observations[0]


def test_an_observables_block_may_list_several_variables_on_one_line(tmp_path):
    """Seeing s as well tells all three states apart."""
    pomdp = load_text(tmp_path, OBSERVABLES.replace(OBSERVABLES_BLOCK, "observables o, s endobservables"))[0].pomdp
    assert pomdp.nr_observations == 3


def test_the_observation_valuations_of_a_block_are_the_values_of_its_variables(tmp_path):
    """Storm reads the block of a single POMDP itself; declarations written for it give s the value of o, stormchecker/storm#1202."""
    pomdp = load_text(tmp_path, OBSERVABLES.replace(OBSERVABLES_BLOCK, "observables o, s endobservables"))[0].pomdp
    names, observation_valuations = paynt.dt._utils.get_observation_valuations(pomdp)
    state_names, state_valuations = paynt.dt._utils.get_state_valuations(pomdp)
    assert observation_valuations == [[valuation[state_names.index(name)] for name in names] for valuation in state_valuations]


def test_a_family_of_pomdps_reads_its_observables_block(tmp_path):
    """The observation evaluator of a family reads only declarations, which PAYNT writes for the block."""
    text = OBSERVABLES.replace(OBSERVABLES_BLOCK, "observables o endobservables\n\nhole int T in {1,2};").replace("[b] s=0 -> (s'=2)", "[b] s=0 -> (s'=T)")
    factory = load_text(tmp_path, text)[0]
    assert type(factory) is paynt.mdp_family.pomdp.PomdpFamilyColoredMdpFactory
    assert factory.obs_evaluator.num_obs_classes == 2


def test_a_missing_sketch_is_reported(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        sketch.Sketch.load_sketch(str(tmp_path / "missing.templ"), str(tmp_path / "missing.props"))


@pytest.mark.parametrize(
    ("project", "owner", "reader"),
    [("tests/smpmc-tiny", stormpy, "parse_prism_program"), ("tests/posmg-mec-test", DrnParser, "read_drn")],
)
def test_parsing_writes_nothing_next_to_the_sketch(tmp_path, monkeypatch, project, owner, reader):
    """Another run may read the same folder at the same time, and the folder may be read-only."""
    folder = tmp_path / "project"
    shutil.copytree(os.path.join(paynt_models_dir, project), folder)
    before = sorted(os.listdir(folder))
    seen = []
    read = getattr(owner, reader)

    def read_and_look(path, *args, **kwargs):
        seen.append(sorted(os.listdir(folder)))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(owner, reader, read_and_look)
    sketch.Sketch.load_sketch(str(folder / "sketch.templ"), str(folder / "sketch.props"))
    assert seen and all(listing == before for listing in seen)


def test_a_umb_archive_loads_as_the_model_in_it(tmp_path):
    options = stormpy.BuilderOptions()
    options.set_build_all_labels(True)
    options.set_build_choice_labels(True)
    options.set_build_state_valuations(True)
    model = stormpy.build_model(stormpy.parse_prism_program(get_sketch_paths("tests/dt-orchard")[0]), options=options)
    stormpy.io.export_to_umb(model, str(tmp_path / "model.umb"))
    (tmp_path / "sketch.props").write_text('Pmax=? [F "goal"]\n')
    factory, _task = sketch.Sketch.load_sketch(str(tmp_path / "model.umb"), str(tmp_path / "sketch.props"))
    assert factory.build().underlying_mdp.nr_states == model.nr_states


class TestProperties:
    def test_a_line_may_hold_several_properties(self, tmp_path):
        (tmp_path / "sketch.props").write_text('R{"time"}<=4 [F "arrived"]; R{"energy"}min=? [F "arrived"];\n')
        _factory, task = sketch.Sketch.load_sketch(get_sketch_paths("tests/time-energy")[0], str(tmp_path / "sketch.props"))
        assert len(task.specification.constraints) == 1 and task.specification.has_optimality

    def test_given_properties_are_read_instead_of_the_file(self, tmp_path):
        """The target s=2 is a variable of the program."""
        _factory, task = sketch.Sketch.load_sketch(
            get_sketch_paths("tests/time-energy")[0], str(tmp_path / "missing.props"), properties='R{"time"}<=4 [F s=2]\nR{"energy"}min=? [F s=2]'
        )
        assert len(task.specification.constraints) == 1 and task.specification.has_optimality

    @pytest.mark.parametrize(
        ("model", "properties"),
        [("umb", 'P>=0.5 [F "goal"]; Pmax=? [F "goal"]'), ("drn", '<<0>> P>=0.5 [F "goal"]; <<0>> Pmax=? [F "goal"]')],
    )
    def test_given_properties_are_read_for_a_model_file(self, tmp_path, model, properties):
        _factory, task = sketch.Sketch.load_sketch(model_file(tmp_path, model), None, properties=properties)
        assert len(task.specification.constraints) == 1 and task.specification.has_optimality

    @pytest.mark.parametrize("model", ["umb", "drn"])
    def test_a_property_that_does_not_parse_is_reported_for_a_model_file(self, tmp_path, model):
        """Not as a file of no known format."""
        with pytest.raises(InvalidInputError, match="Parsing error"):
            sketch.Sketch.load_sketch(model_file(tmp_path, model), None, properties='Pmax=? [F "goal"')

    @pytest.mark.parametrize(
        ("properties", "message"),
        [
            ('P=? [F "arrived"]', "neither a constraint with a bound"),
            ('Pmax>=0.5 [F "arrived"]', "neither a constraint with a bound"),
            ('LRAmax=? ["arrived"]', "a property is a probability"),
            ('Pmax=? [F "nolabel"]', "uses the label nolabel, which the model does not have"),
            ('R{"nope"}min=? [F "arrived"]', "uses the reward model nope, which the model does not have"),
            ('Rmin=? [F "arrived"]', "names no reward model, but the model has several: energy, time"),
        ],
    )
    def test_an_incorrect_property_is_reported(self, properties, message):
        with pytest.raises(PayntError, match=message):
            sketch.Sketch.load_sketch(get_sketch_paths("tests/time-energy")[0], None, properties=properties)

    @pytest.mark.parametrize(("model", "properties"), [("umb", 'Pmax=? [F "nolabel"]'), ("drn", '<<0>> Pmax=? [F "nolabel"]')])
    def test_a_label_that_a_model_file_does_not_have_is_reported(self, tmp_path, model, properties):
        with pytest.raises(InvalidInputError, match="uses the label nolabel, which the model does not have"):
            sketch.Sketch.load_sketch(model_file(tmp_path, model), None, properties=properties)


def model_file(tmp_path, model):
    """The model of dt-orchard as a UMB archive, or the POSMG of posmg-mec-test, a DRN file."""
    if model == "drn":
        return get_sketch_paths("tests/posmg-mec-test")[0]
    options = stormpy.BuilderOptions()
    options.set_build_all_labels(True)
    options.set_build_choice_labels(True)
    options.set_build_state_valuations(True)
    built = stormpy.build_model(stormpy.parse_prism_program(get_sketch_paths("tests/dt-orchard")[0]), options=options)
    stormpy.io.export_to_umb(built, str(tmp_path / "model.umb"))
    return str(tmp_path / "model.umb")
