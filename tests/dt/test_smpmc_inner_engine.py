"""SynthesizerSMPMC as DtSynthesizer's inner engine (over the tree's ColoringGeneral), instead of the default SynthesizerARDt (over ColoringSmt); see
paynt.dt._utils and DtColoredMdpFactory.reset_tree.

Depth 0 is compared against SynthesizerARDt directly; its optimum on dt-orchard, 0.4845..., is pinned in test_dt_synthesizer.py too. Deeper trees are compared
against optima pinned from SynthesizerARDt over ColoringSmt, an independent engine; they are feasible for SMPMC thanks to conflicts minimized with
ColoringGeneral.relevantParameters.
"""

from __future__ import annotations

import random

import pytest

import paynt.api
import paynt.model.model
import paynt.parser.sketch
import paynt.dt._utils
import paynt.dt.api
import paynt.dt.dtnest
import paynt.dt.result
import paynt.dt.synthesizer
import paynt.dt.synthesizer_ar_dt
import paynt.dt.task
import paynt.synthesizer.smpmc
import paynt.synthesizer.smpmc.checker
import paynt.utils.timer

from tests.helpers.models import get_sketch_paths, load_sketch

PROJECTS = ["tests/dt-orchard", "tests/dt-maze"]
INNER_ENGINES = {"ar": paynt.dt.synthesizer_ar_dt.SynthesizerARDt, "smpmc": paynt.synthesizer.smpmc.SynthesizerSMPMC}


@pytest.fixture
def inner_engines(monkeypatch):
    """The inner engines that DtSynthesizer builds, in order."""
    built = []

    def make_and_record(method, colored_mdp, task):
        synthesizer = paynt.dt._utils.make_inner_synthesizer(method, colored_mdp, task)
        built.append(synthesizer)
        return synthesizer

    monkeypatch.setattr(paynt.dt.synthesizer, "make_inner_synthesizer", make_and_record)
    return built


def only_smpmc(engines):
    return len(engines) > 0 and all(isinstance(engine, paynt.synthesizer.smpmc.SynthesizerSMPMC) for engine in engines)


@pytest.mark.parametrize("project", PROJECTS)
class TestSmpmcInnerEngineMatchesArDtAtDepthZero:
    def test_synthesize_tree_reaches_the_same_optimum(self, project, inner_engines):
        factory, task = load_sketch(project)
        smpmc_synth = paynt.dt.synthesizer.DtSynthesizer(factory, task, method="smpmc")
        smpmc_synth.synthesize_tree(0)
        assert only_smpmc(inner_engines)

        factory_ar, task_ar = load_sketch(project)
        ar_synth = paynt.dt.synthesizer.DtSynthesizer(factory_ar, task_ar, method="ar")
        ar_synth.synthesize_tree(0)

        assert smpmc_synth.best_tree is not None
        assert smpmc_synth.best_tree_value == pytest.approx(ar_synth.best_tree_value, abs=1e-6)


class TestApiRouting:
    def test_get_synthesizer_routes_method_smpmc_to_dt_synthesizer_with_smpmc_inner_engine(self):
        factory, task = load_sketch("tests/dt-orchard")
        synthesizer = paynt.api.get_synthesizer(factory, task, method="smpmc")
        assert isinstance(synthesizer, paynt.dt.synthesizer.DtSynthesizer)
        assert synthesizer.method == "smpmc"

    def test_dtnest_searches_subtrees_with_the_engine(self):
        factory, task = load_sketch("tests/dt-orchard")
        synthesizer = paynt.api.get_synthesizer(factory, task, method="smpmc", dtnest=True)
        assert synthesizer.subtree_method == "smpmc"
        # its own tree stays over AR's coloring
        assert synthesizer.method == "ar"

    def test_dtnest_with_the_default_method_routes_to_dtnest(self):
        factory, task = load_sketch("tests/dt-orchard", task_kwargs={"tree_depth": 0})
        assert isinstance(paynt.api.get_synthesizer(factory, task, dtnest=True), paynt.dt.dtnest.DtNest)

    def test_mapping_a_scheduler_rejects_method_smpmc(self):
        """What --tree-map-scheduler sets: a scheduler file to map.

        SMPMC has nothing to search there.
        """
        factory, task = load_sketch("tests/dt-orchard")
        factory.build_task.scheduler_path = "scheduler.json"
        with pytest.raises(ValueError, match="mapping a scheduler to a tree does not support engine 'smpmc'"):
            paynt.api.get_synthesizer(factory, task, method="smpmc")
        assert paynt.api.get_synthesizer(factory, task, method="ar").method == "ar"

    def test_hybrid_on_a_dt_sketch_is_rejected_with_a_clear_error(self):
        factory, task = load_sketch("tests/dt-orchard")
        with pytest.raises(ValueError, match="decision-tree synthesis supports engine 'onebyone', 'ar', 'cegis' or 'smpmc', got 'hybrid'"):
            paynt.api.get_synthesizer(factory, task, method="hybrid")

    def test_default_method_ar_is_unaffected(self):
        """get_synthesizer's default routing for "dt" (no explicit --engine) builds a ColoringSmt-backed DtSynthesizer."""
        factory, task = load_sketch("tests/dt-orchard")
        synthesizer = paynt.api.get_synthesizer(factory, task)
        assert isinstance(synthesizer, paynt.dt.synthesizer.DtSynthesizer)
        assert synthesizer.method == "ar"
        assert synthesizer.colored_mdp.coloring.__class__.__name__ == "ColoringSmt"


class TestSmpmcOnDeeperTrees:
    """Optima pinned from SynthesizerARDt over ColoringSmt; SMPMC proves optimality, so agreeing with that independent engine is the check.

    This needs ColoringGeneral.relevantParameters: with the static per-state supports (every tree parameter, for every state) the conflicts never shrink and the
    search is far slower (dt-orchard depth 1).
    """

    @pytest.mark.parametrize(
        ("project", "depth", "optimum"),
        [
            ("tests/dt-orchard", 1, 0.4882931556949054),
            ("tests/dt-maze", 1, 114.8076923076909),
            ("tests/dt-maze", 2, 20.948148711838865),
        ],
    )
    def test_reaches_the_optimum(self, project, depth, optimum, inner_engines):
        factory, task = load_sketch(project)
        synthesizer = paynt.dt.synthesizer.DtSynthesizer(factory, task, method="smpmc")
        synthesizer.synthesize_tree(depth, timeout=120)
        assert only_smpmc(inner_engines)
        assert synthesizer.best_tree is not None
        assert synthesizer.best_tree_value == pytest.approx(optimum, rel=1e-9)


class TestTreeSequenceOnDeeperTrees:
    """synthesize_tree_sequence tries every depth up to max_depth - 1, each seeded with the best tree of the depths before: the search runs on the subspace
    that hint describes first and on the whole space after, which depth 0 never does."""

    def test_the_depth_2_optimum_of_the_maze_is_reached_through_the_shallower_depths(self, inner_engines):
        factory, task = load_sketch("tests/dt-maze")
        smpmc_synth = paynt.dt.synthesizer.DtSynthesizer(factory, task, method="smpmc")
        smpmc_synth.synthesize_tree_sequence(opt_result_value=0.0, overall_timeout=600, max_depth=3)
        assert len(inner_engines) == 3 and only_smpmc(inner_engines)
        assert smpmc_synth.best_tree is not None
        assert smpmc_synth.best_tree.get_depth() == 2
        assert smpmc_synth.best_tree_value == pytest.approx(20.948148711838865, rel=1e-9)

        factory_ar, task_ar = load_sketch("tests/dt-maze")
        ar_synth = paynt.dt.synthesizer.DtSynthesizer(factory_ar, task_ar, method="ar")
        ar_synth.synthesize_tree_sequence(opt_result_value=0.0, overall_timeout=600, max_depth=3)
        assert smpmc_synth.best_tree_value == pytest.approx(ar_synth.best_tree_value, abs=1e-6)

    def test_a_tree_that_is_good_enough_ends_the_sequence_early(self):
        """opt_result_value is what the unrestricted optimum is; a tree within 0.1 % of it needs no deeper one."""
        factory, task = load_sketch("tests/dt-orchard")
        synthesizer = paynt.dt.synthesizer.DtSynthesizer(factory, task, method="smpmc")
        synthesizer.synthesize_tree_sequence(opt_result_value=0.4845, overall_timeout=300, max_depth=3)
        assert synthesizer.best_tree.get_depth() == 0
        assert synthesizer.best_tree_value == pytest.approx(0.48450450140758644, rel=1e-9)


class TestConstraintProperty:
    """A threshold instead of an optimum: a tree exists exactly when the threshold is within what its depth can reach.

    The orchard's optima, pinned above, are 0.4845... at depth 0 and 0.4882... at depth 1.
    """

    @staticmethod
    def synthesize(tmp_path, threshold, depth, method="smpmc"):
        props_path = tmp_path / "threshold.props"
        props_path.write_text(f"P>={threshold} [F goal]\n")
        sketch_path, _ = get_sketch_paths("tests/dt-orchard")
        factory, task = paynt.parser.sketch.Sketch.load_sketch(sketch_path, str(props_path))
        synthesizer = paynt.dt.synthesizer.DtSynthesizer(factory, task, method=method)
        synthesizer.synthesize_tree(depth, timeout=600)
        return synthesizer, task

    @pytest.mark.parametrize(
        ("method", "threshold", "depth", "satisfiable"),
        [
            *[(method, *case) for method in INNER_ENGINES for case in [(0.48, 0, True), (0.488, 0, False), (0.49, 0, False), (0.488, 1, True)]],
            # AR needs more than a minute for this one
            ("smpmc", 0.4885, 1, False),
        ],
    )
    def test_a_tree_is_found_exactly_when_the_threshold_is_reachable(self, tmp_path, method, threshold, depth, satisfiable, inner_engines):
        synthesizer, _task = self.synthesize(tmp_path, threshold, depth, method)
        [engine] = inner_engines
        assert type(engine) is INNER_ENGINES[method]
        # no tree because there is none, not because the time ran out
        assert not engine.time_limit_reached()
        assert (synthesizer.best_tree is not None) is satisfiable
        # a constraint has no value to report, as for every other engine
        assert synthesizer.best_tree_value is None

    def test_the_tree_found_satisfies_the_constraint(self, tmp_path):
        synthesizer, task = self.synthesize(tmp_path, 0.488, 1)
        inner = paynt.dt._utils.make_inner_synthesizer("smpmc", synthesizer.colored_mdp, task)
        inner.synthesize(keep_optimum=True)
        assert inner.best_assignment is not None
        dtmc = synthesizer.colored_mdp.build_assignment(inner.best_assignment)
        result = dtmc.check_specification(task.specification)
        assert result.constraints_result.sat
        assert result.constraints_result.results[0].value >= 0.488


class TestDtSynthesizerRun:
    """The whole driver, as the command line runs it: the unrestricted optimum, the tree, its simplification and the result."""

    @pytest.fixture(autouse=True)
    def global_timer(self, monkeypatch):
        monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
        paynt.utils.timer.GlobalTimer.start(None)

    @pytest.mark.parametrize("method", INNER_ENGINES)
    def test_the_result_carries_the_tree_and_its_value(self, method, inner_engines):
        # the depth is a task option: a library call sets it explicitly, as the command line does with --tree-depth
        factory, task = load_sketch("tests/dt-orchard", task_kwargs={"tree_depth": 0})
        result = paynt.dt.synthesizer.DtSynthesizer(factory, task, method=method).run()
        assert len(inner_engines) > 0 and all(type(built) is INNER_ENGINES[method] for built in inner_engines)
        assert isinstance(result, paynt.dt.result.DtResult)
        assert result.success
        assert result.value == pytest.approx(0.48450450140758644, rel=1e-9)
        assert result.tree is not None and result.tree.get_depth() == 0

    def test_the_search_is_named_after_its_inner_engine(self):
        factory, task = load_sketch("tests/dt-orchard", task_kwargs={"tree_depth": 0})
        assert paynt.dt.synthesizer.DtSynthesizer(factory, task, method="ar").method_name == "AR (decision tree)"
        assert paynt.dt.synthesizer.DtSynthesizer(factory, task, method="smpmc").method_name == "smpmc (decision tree)"


class TestInnerEngineFactory:
    def test_every_supported_method_builds_its_engine_over_its_own_coloring(self):
        factory, task = load_sketch("tests/dt-orchard")
        assert paynt.dt._utils.DT_INNER_METHODS == ("onebyone", "ar", "cegis", "smpmc")
        ar = paynt.dt._utils.make_inner_synthesizer("ar", factory.reset_tree(0), task)
        assert isinstance(ar, paynt.dt.synthesizer_ar_dt.SynthesizerARDt)
        assert type(ar.colored_mdp.coloring).__name__ == "ColoringSmt"
        for method in ("onebyone", "cegis", "smpmc"):
            engine = paynt.dt._utils.make_inner_synthesizer(method, factory.reset_tree(0, general=True), task)
            assert type(engine.colored_mdp.coloring).__name__ == "ColoringGeneral"
        assert isinstance(engine, paynt.synthesizer.smpmc.SynthesizerSMPMC)


class TestConflictsOnTrees:
    """The soundness of ColoredMdpTheory's conflicts on a general coloring: whenever it learns a conflict smaller than the parameters fixed, every full
    assignment agreeing with the conflict must be refuted too (checked by model-checking the extension directly), or the learned clause would prune a real
    solution."""

    @pytest.mark.parametrize(
        ("project", "threshold", "polarity"),
        [
            # only trees needing fewer than 30 steps improve: most partial trees are refuted as `viable`
            ("tests/dt-maze", 30.0, True),
            # every tree improves: many partial trees are refuted as `not viable`, i.e. even their worst case improves
            ("tests/dt-maze", 1e6, False),
            ("tests/dt-orchard", 0.4884, True),
            ("tests/dt-orchard", 0.3, False),
        ],
    )
    def test_every_extension_of_a_smaller_conflict_is_refuted_too(self, project, threshold, polarity):
        factory, task = load_sketch(project)
        colored_mdp = factory.reset_tree(2, general=True)
        parameter_space = colored_mdp.parameter_space
        optimality = task.specification.optimality
        optimality.update_optimum(threshold)
        theory = paynt.synthesizer.smpmc.checker.ColoredMdpTheory(colored_mdp, optimality, None)

        rng = random.Random(1)
        smaller = 0
        for _ in range(100):
            fixed = {p: rng.choice(parameter_space.parameter_options(p)) for p in range(parameter_space.num_parameters) if rng.random() < 0.7}
            refutation = theory.check(fixed, polarity)
            if refutation is None or len(refutation.conflict_parameters) == len(fixed):
                continue
            smaller += 1
            conflict = set(refutation.conflict_parameters)
            assert conflict <= set(fixed)
            for _ in range(4):
                extension = parameter_space.copy()
                for p in range(parameter_space.num_parameters):
                    extension.parameter_set_options(p, [fixed[p] if p in conflict else rng.choice(parameter_space.parameter_options(p))])
                result = theory._model_check(colored_mdp.build_assignment(extension), polarity, several_designs=False)
                assert result.sat is not polarity, f"extension of conflict {sorted(conflict)} is not refuted"
        assert smaller > 0, "no refutation had a conflict smaller than the fixed parameters: the check proves nothing about minimization"


def map_optimal_scheduler(project, max_depth, method="ar"):
    """Map Storm's optimal scheduler of the project's MDP to a tree of at most max_depth, through the library entry point."""
    factory, task = load_sketch(project)
    scheduler = paynt.model.model.Mdp(factory.underlying_mdp).model_check_property(task.get_property()).result.get_scheduler()
    build_task = paynt.dt.task.DtTask(tree_depth=max_depth)
    build_task.set_scheduler_to_map(scheduler)
    return paynt.dt.api.synthesize(factory, task, build_task, method=method)


class TestMapScheduler:
    """Mapping a scheduler to a tree is one satisfiability query per depth, answered by ColoringSmt; there is nothing for SMPMC to search, so it is refused.

    That the tree makes exactly the scheduler's choices is checked where the query is answered, see TestAreChoicesConsistentMatchesColoringSmt.
    """

    def test_the_optimal_scheduler_of_the_maze_is_mapped_to_a_tree_of_depth_3(self):
        result = map_optimal_scheduler("tests/dt-maze", 4)
        assert result.success
        assert result.tree.get_depth() == 3
        assert len(result.tree.collect_nonterminals()) == 5
        # the optimum of the MDP, as the tree makes the choices of its optimal scheduler
        assert result.value == pytest.approx(6.889153192908649, rel=1e-6)

    @pytest.mark.parametrize(("project", "max_depth"), [("tests/dt-maze", 2), ("tests/dt-orchard", 2)])
    def test_no_tree_is_found_when_the_optimal_scheduler_needs_a_deeper_one(self, project, max_depth):
        assert not map_optimal_scheduler(project, max_depth).success

    def test_method_smpmc_is_refused(self):
        with pytest.raises(ValueError, match="mapping a scheduler to a tree does not support engine 'smpmc'"):
            map_optimal_scheduler("tests/dt-maze", 4, "smpmc")

    def test_the_method_is_checked(self):
        factory, task = load_sketch("tests/dt-maze")
        with pytest.raises(ValueError, match="decision-tree synthesis supports"):
            paynt.dt.synthesizer.DtSynthesizer(factory, task, method="hybrid")


class TestLibraryEntryPointTakesTheMethod:
    def test_synthesizing_trees_through_paynt_dt_api_with_smpmc(self, inner_engines):
        factory, task = load_sketch("tests/dt-maze")
        smpmc = paynt.dt.api.synthesize(factory, task, paynt.dt.task.DtTask(tree_depth=1), use_solver="dtpaynt", method="smpmc")
        assert only_smpmc(inner_engines)
        factory, task = load_sketch("tests/dt-maze")
        ar = paynt.dt.api.synthesize(factory, task, paynt.dt.task.DtTask(tree_depth=1), use_solver="dtpaynt")
        assert smpmc.success and ar.success
        assert smpmc.value == pytest.approx(ar.value, abs=1e-6)


class TestEveryInnerEngine:
    @pytest.mark.parametrize("method", paynt.dt._utils.DT_INNER_METHODS)
    @pytest.mark.parametrize(("depth", "optimum"), [(0, 167.384615), (1, 114.807692)])
    def test_the_engines_find_the_same_optimum(self, method, depth, optimum):
        factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": depth})
        assert paynt.dt.synthesizer.DtSynthesizer(factory, task, method=method).run().value == pytest.approx(optimum, rel=1e-4)

    @pytest.mark.parametrize("method", paynt.dt._utils.DT_INNER_METHODS)
    def test_the_engines_enumerate_the_trees(self, method):
        # each depth searched with nodes made by hand, see synthesize_tree_sequence, which reads the time limit of the run
        paynt.utils.timer.GlobalTimer.start(None)
        factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 1, "tree_enumeration": True})
        assert paynt.dt.synthesizer.DtSynthesizer(factory, task, method=method).run().value == pytest.approx(114.807692, rel=1e-4)

    @pytest.mark.parametrize("method", ["onebyone", "cegis", "smpmc"])
    def test_dtnest_finds_the_tree_ar_does(self, method):
        factory, task = load_sketch("tests/dt-maze")
        expected = paynt.dt.dtnest.DtNest(factory, task).run().value
        factory, task = load_sketch("tests/dt-maze")
        assert paynt.dt.dtnest.DtNest(factory, task, method=method).run().value == pytest.approx(expected, rel=1e-4)
