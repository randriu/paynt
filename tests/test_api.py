"""paynt.api.get_synthesizer: the synthesizer each kind of model gets (decision trees with SMPMC: tests/dt/test_smpmc_inner_engine.py)."""

import pytest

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

from tests.helpers.models import load_sketch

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
