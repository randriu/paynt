from pathlib import Path

import pytest
import stormpy

import paynt.colored_mdp
import paynt.dt
import paynt.dt._utils
import paynt.parser.sketch
import paynt.utils.error_handling
from paynt.examples import paynt_models_dir

from tests.helpers.models import load_sketch
from tests.helpers.storm_bugs import observation_valuations


class TestDtColoredMdpFactory:
    def test_load_sketch_produces_a_dt_colored_mdp(self, dt_orchard):
        """An MDP without holes is a decision-tree sketch."""
        assert type(dt_orchard.colored_mdp) is paynt.colored_mdp.ColoredMdp
        assert dt_orchard.colored_mdp.feature_kind == "dt"
        assert isinstance(dt_orchard.colored_mdp.feature_info, paynt.dt._utils.DtInfo)

    @pytest.mark.parametrize("depth", [0, 2])
    def test_build_produces_a_tree_at_build_tasks_configured_depth(self, dt_orchard, depth):
        assert dt_orchard.factory.build_task is not None
        dt_orchard.factory.build_task.tree_depth = depth
        colored_mdp = dt_orchard.factory.build()
        assert colored_mdp.feature_info.decision_tree.get_depth() == depth

    def test_a_sketch_loaded_without_settings_builds_a_tree_of_depth_0(self, dt_orchard):
        """The default of the library is that of the command line (--tree-depth 0), though the task that Sketch.load_sketch makes is the one of dtnest."""
        assert dt_orchard.factory.build_task is not None
        assert dt_orchard.factory.build_task.tree_depth == 0
        assert dt_orchard.factory.build().feature_info.decision_tree.get_depth() == 0

    def test_reset_tree_produces_a_fresh_colored_mdp(self, dt_orchard):
        reset = dt_orchard.factory.reset_tree(2)
        assert reset.feature_kind == "dt"
        assert reset.feature_info.decision_tree.get_depth() == 2
        # the identity data (computed once at construction) must carry over unchanged across reset_tree
        assert reset.feature_info.action_labels is dt_orchard.colored_mdp.feature_info.action_labels

    def test_a_factory_without_a_task_builds_a_tree_on_request(self, dt_orchard):
        factory = paynt.dt.DtColoredMdpFactory(dt_orchard.colored_mdp.underlying_mdp)
        assert factory.build_task is None
        assert factory.reset_tree(0).feature_info.decision_tree.get_depth() == 0


class TestPomdp:
    """The tree of a POMDP reads its observation valuations."""

    def test_the_tree_reads_the_observation_of_each_state(self):
        """dt-pomdp: the agent sees o = 2*(c >= 6) + (c odd) of the secret c in the 12 states after the placement."""
        factory, _ = load_sketch("tests/dt-pomdp", task_kwargs={"tree_depth": 0})
        assert [variable.name for variable in factory.variables] == ["o"]
        names, state_valuations = paynt.dt._utils.get_state_valuations(factory.underlying_mdp)
        relevant = list(factory.state_is_relevant_bv)
        assert len(relevant) == 12
        for state in relevant:
            c = state_valuations[state][names.index("c")]
            assert factory.relevant_state_valuations[state] == [2 * (c >= 6) + c % 2]

    @observation_valuations
    def test_distinct_observations_have_distinct_valuations(self):
        """Pomdp-maze: six observables tell its observations apart."""
        pomdp_factory, _ = load_sketch("tests/pomdp-maze")
        factory = paynt.dt.DtColoredMdpFactory(pomdp_factory.pomdp)
        relevant = list(factory.state_is_relevant_bv)
        observations = {pomdp_factory.pomdp.observations[state] for state in relevant}
        valuations = {tuple(factory.relevant_state_valuations[state]) for state in relevant}
        assert len(valuations) == len(observations)

    def test_with_memory_a_state_reads_its_observation_and_its_node(self):
        """Dt-fsc with 2 nodes: each state has a copy in each node, each choice a copy for each next node."""
        factory, _ = load_sketch("tests/dt-fsc", task_kwargs={"tree_depth": 0, "memory_size": 2})
        info = factory.pomdp_tree_info
        assert [variable.name for variable in factory.variables] == ["phase", "seen", "mem"]
        assert sorted(info.state_node) == [0] * 9 + [1] * 9
        assert {"wait, mem'=0", "wait, mem'=1"} <= set(factory.action_labels)
        for state in factory.state_is_relevant_bv:
            phase, seen, node = factory.relevant_state_valuations[state]
            assert node == info.state_node[state]
            label = info.observation_labels[info.state_observation[state]]
            assert f"phase={phase}" in label and f"seen={seen}" in label

    def test_the_memory_variable_keeps_clear_of_the_observables(self, tmp_path):
        (tmp_path / "sketch.templ").write_text((Path(paynt_models_dir) / "tests/dt-fsc/sketch.templ").read_text().replace("seen", "mem"))
        (tmp_path / "sketch.props").write_text('Pmax=? [F "goal"]\n')
        factory, _ = paynt.parser.sketch.Sketch.load_sketch(
            str(tmp_path / "sketch.templ"), str(tmp_path / "sketch.props"), task_kwargs={"tree_depth": 0, "memory_size": 2}
        )
        assert sorted(variable.name for variable in factory.variables) == ["mem", "mem_", "phase"]

    def test_a_pomdp_without_observation_valuations_is_refused(self, tmp_path):
        """Dt-pomdp written as DRN, which keeps no observation valuations."""
        pomdp_factory, _ = load_sketch("tests/dt-pomdp")
        stormpy.io.export_to_drn(pomdp_factory.pomdp, str(tmp_path / "sketch.drn"))
        (tmp_path / "sketch.props").write_text('Pmax=? [F "goal"]\n')
        with pytest.raises(paynt.utils.error_handling.InvalidInputError, match="observation valuations"):
            paynt.parser.sketch.Sketch.load_sketch(str(tmp_path / "sketch.drn"), str(tmp_path / "sketch.props"), task_kwargs={"tree_depth": 0})

    def test_a_scheduler_is_not_mapped_to_a_tree_with_memory(self):
        with pytest.raises(paynt.utils.error_handling.UnsupportedError, match="--tree-map-scheduler"):
            load_sketch("tests/dt-fsc", task_kwargs={"tree_depth": 0, "memory_size": 2, "scheduler_path": "scheduler.json"})

    def test_fsc_with_trees_is_refused_for_an_mdp(self):
        with pytest.raises(paynt.utils.error_handling.UnsupportedError, match="--fsc-with-trees"):
            load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 0, "fsc_with_trees": True})
