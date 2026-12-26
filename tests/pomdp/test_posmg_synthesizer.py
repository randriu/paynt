import re

import pytest

import paynt.pomdp.posmg


class TestPosmgSynthesis:
    def test_synthesize_improves_with_memory_unfolding(self, posmg_test_game):
        """A second memory node improves the optimum from 0.375 to 0.4395 (solver output, regression values).

        posmg-mec-test cannot show this: each of its
        observations is a single state.
        """
        synthesizer = paynt.pomdp.posmg.PosmgSynthesizer(posmg_test_game.factory, posmg_test_game.task)

        assignment_k1 = synthesizer.synthesize(synthesizer.colored_mdp.parameter_space, print_stats=False)
        optimum_k1 = synthesizer.task.specification.optimality.optimum
        assert optimum_k1 == pytest.approx(0.375, abs=1e-4)
        # the opponent's parameters stay open: the FSC works against each of its choices
        assert str(assignment_k1) == "A(P0,O1,M0)=dbl, A(P0,O2,M0)=add, A(P1,S0,M0): {odd,even}"

        synthesizer.colored_mdp = synthesizer.colored_mdp_factory.set_imperfect_memory_size(2)
        assignment_k2 = synthesizer.synthesize(synthesizer.colored_mdp.parameter_space, print_stats=False)
        optimum_k2 = synthesizer.task.specification.optimality.optimum
        assert optimum_k2 == pytest.approx(0.439453, abs=1e-4)
        assert optimum_k2 > optimum_k1
        # several designs are optimal; each one leaves memory node 0 somewhere, else it would be no better than optimum_k1
        assert re.search(r"M\(P\d,\w+,M0\)=1", str(assignment_k2))
        assert str(assignment_k2).endswith("A(P1,S0,M0): {odd,even}, A(P1,S0,M1): {odd,even}")
