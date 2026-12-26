import gc

import pytest

import paynt.colored_mdp
import paynt.pomdp.posmg
import paynt.pomdp.posmg._utils
import paynt.synthesizer.search_node
import paynt.synthesizer.synthesizer

from tests.helpers.models import load_sketch


class TestPosmgColoredMdpFactory:
    def test_load_sketch_produces_a_posmg_colored_mdp(self, posmg_mec_test):
        assert type(posmg_mec_test.colored_mdp) is paynt.colored_mdp.ColoredMdp
        assert posmg_mec_test.colored_mdp.feature_kind == "posmg"
        assert isinstance(posmg_mec_test.colored_mdp.feature_info, paynt.pomdp.posmg._utils.PosmgInfo)

    def test_create_smg_from_mdp_attaches_player_indications(self, posmg_mec_test):
        node = paynt.synthesizer.search_node.SearchNode(posmg_mec_test.colored_mdp.parameter_space.copy())
        node.mdp, node.selected_choices = posmg_mec_test.colored_mdp.build(node.parameter_space)
        smg = paynt.pomdp.posmg._utils.create_smg_from_mdp(posmg_mec_test.colored_mdp.feature_info, node.mdp)
        assert smg.states == node.mdp.states


def test_the_colored_mdp_outlives_its_factory():
    # the manager in feature_info holds a C++ reference to the game, which the factory owned
    factory, task = load_sketch("tests/posmg-test-game")
    colored_mdp = factory.build()
    del factory
    gc.collect()
    _garbage = [list(range(1000)) for _ in range(2000)]
    result = paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, "ar").run()
    assert result.value == pytest.approx(0.375, abs=1e-4)
