"""The command line run in this process, through click's test runner: a synthesis run, and the exports read back and compared with the model PAYNT builds."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import shutil
import signal
from types import SimpleNamespace

import click
import pytest
import stormpy
from click.testing import CliRunner

import paynt
import paynt.api
import paynt.cli
import paynt.parser.sketch
import paynt.specification.property
import paynt.utils.timer
from paynt.examples import paynt_models_dir

from tests.helpers.models import load_colored_mdp, load_sketch


@pytest.fixture
def run_paynt(monkeypatch, tmp_path):
    """Runs the command line on a copy of a project of models/ and returns the folder of the copy and what was printed."""
    # the command line starts the global timer
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)

    def run(project, *args):
        folder = tmp_path / os.path.basename(project)
        shutil.copytree(os.path.join(paynt_models_dir, project), folder)
        result = CliRunner().invoke(paynt.cli.paynt_run, [str(folder), *args])
        assert result.exit_code == 0, repr(result.exception)
        return folder, result.output

    return run


def test_a_run_logs_the_optimum_and_a_design_that_attains_it(run_paynt, caplog):
    """At most 4 hours, the least energy: 4 units, with the trips of 4 hours."""
    caplog.set_level("INFO")
    run_paynt("tests/time-energy", "--props", "optimality.props", "--engine", "cegis")
    assert "optimum: 4.0\nbounds: [4.0, 4.0]" in caplog.text
    assert any(f"FIRST={first}, SECOND={second}" in caplog.messages for first, second in [(0, 2), (1, 1), (2, 0)])


def test_properties_given_on_the_command_line(run_paynt, caplog):
    """optimality.props of time-energy, on one line."""
    caplog.set_level("INFO")
    run_paynt("tests/time-energy", "--prop", 'R{"time"}<=4 [F "arrived"]; R{"energy"}min=? [F s=2]')
    assert "optimum: 4.0" in caplog.text


def test_a_tree_depth_gives_a_tree_for_a_pomdp(run_paynt, caplog):
    caplog.set_level("INFO")
    run_paynt("tests/dt-pomdp", "--tree-depth", "2")
    assert "tree: depth 2" in caplog.text


def test_a_tree_for_a_pomdp_has_the_memory_of_the_fsc_memory_size(run_paynt, caplog):
    """Dt-fsc: with 2 nodes, a tree of depth 2 wins always."""
    caplog.set_level("INFO")
    run_paynt("tests/dt-fsc", "--tree-depth", "2", "--fsc-memory-size", "2")
    assert "optimum: 1.0" in caplog.text
    assert "MDP upper bound: 1.0" in caplog.text


def test_fsc_with_trees_gives_each_memory_node_a_tree(run_paynt, caplog):
    caplog.set_level("INFO")
    run_paynt("tests/dt-fsc", "--tree-depth", "2", "--fsc-memory-size", "2", "--fsc-with-trees")
    assert "memory node 1:" in caplog.text
    assert "trees of 2 memory nodes: depth 2" in caplog.text


def test_fsc_with_trees_needs_a_tree_depth():
    project = os.path.join(paynt_models_dir, "tests/dt-fsc")
    result = CliRunner().invoke(paynt.cli.paynt_run, [project, "--fsc-memory-size", "2", "--fsc-with-trees"], standalone_mode=False)
    assert isinstance(result.exception, click.UsageError)
    assert "--fsc-with-trees needs --tree-depth" in result.exception.message


def test_prop_and_props_are_not_given_together():
    project = os.path.join(paynt_models_dir, "tests/time-energy")
    # click returns the error instead of printing it, so the test does not depend on how the terminal shows it
    result = CliRunner().invoke(
        paynt.cli.paynt_run, [project, "--props", "optimality.props", "--prop", 'R{"energy"}min=? [F "arrived"]'], standalone_mode=False
    )
    assert isinstance(result.exception, click.UsageError)
    assert "--prop and --props" in result.exception.message


def test_only_the_ar_options_given_reach_the_task(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
    tasks = []
    monkeypatch.setattr(paynt.api, "get_synthesizer", lambda factory, task, *args: tasks.append(task) or SimpleNamespace(run=lambda threshold: None))
    project = os.path.join(paynt_models_dir, "tests/time-energy")
    for args, settings in [
        ([], {}),
        (
            ["--ar-search", "dfs", "--no-ar-harmonization", "--ar-harmonization-backoff", "7"],
            {"search": "dfs", "harmonization": False, "harmonization_backoff": 7},
        ),
    ]:
        result = CliRunner().invoke(paynt.cli.paynt_run, [project, "--props", "optimality.props", *args], standalone_mode=False)
        assert result.exception is None
        assert tasks[-1].ar_settings == settings


def test_the_drn_export_is_the_model_paynt_builds(run_paynt):
    folder, _output = run_paynt("tests/smpmc-tiny", "--export", "drn")
    exported = stormpy.build_model_from_drn(str(folder / "sketch.drn"))
    built = load_colored_mdp("tests/smpmc-tiny")[0].underlying_mdp
    assert str(exported.transition_matrix) == str(built.transition_matrix)
    for label in exported.labeling.get_labels():
        assert exported.labeling.get_states(label) == built.labeling.get_states(label)
    assert list(exported.reward_models) == list(built.reward_models)


def test_the_jani_export_is_the_unfolded_family(run_paynt):
    folder, _output = run_paynt("tests/smpmc-tiny", "--export", "jani")
    jani, _properties = stormpy.parse_jani_model(str(folder / "sketch.jani"))
    exported = stormpy.build_model(jani)
    built = load_colored_mdp("tests/smpmc-tiny")[0].underlying_mdp
    assert str(exported.transition_matrix) == str(built.transition_matrix)


def read_pomdp_solve(path):
    """The rows of every state, as sorted (successor, probability) tuples, one per action, the observation of every state and the number of actions."""
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    observations = {}
    with open(path) as file:
        lines = file.read().splitlines()
    num_actions = int(next(line for line in lines if line.startswith("actions:")).split()[1])
    for line in lines:
        if line.startswith("T:"):
            _, action, state, entry = (part.strip() for part in line.split(":"))
            successor, probability = entry.split()
            rows[int(state)][int(action)].append((int(successor), float(probability)))
        if line.startswith("O:"):
            _, _action, state, entry = (part.strip() for part in line.split(":"))
            observations[int(state)] = int(entry.split()[0])
    return {state: sorted(tuple(sorted(row)) for row in actions.values()) for state, actions in rows.items()}, observations, num_actions


def test_the_pomdp_solve_export_has_the_transitions_and_observations_of_the_pomdp(run_paynt):
    """A state with fewer actions than the file repeats its last one, so only the distinct rows are compared there."""
    folder, _output = run_paynt("tests/pomdp-maze", "--export", "pomdp")
    rows, observations, num_actions = read_pomdp_solve(folder / "sketch.pomdp")
    pomdp = load_sketch("tests/pomdp-maze")[0].pomdp
    matrix = pomdp.transition_matrix
    for state in range(pomdp.nr_states):
        expected = sorted(
            tuple(sorted((entry.column, entry.value) for entry in matrix.get_row(row)))
            for row in range(matrix.get_row_group_start(state), matrix.get_row_group_end(state))
        )
        assert len(rows[state]) == num_actions
        assert sorted(set(rows[state])) == sorted(set(expected))
        assert observations[state] == pomdp.observations[state]


def test_paynt_reads_its_pomdp_solve_export_back(run_paynt):
    folder, _output = run_paynt("tests/pomdp-maze", "--export", "pomdp")
    factory, _task = paynt.parser.sketch.Sketch.load_sketch(str(folder / "sketch.pomdp"), str(folder / "props.pomdp"))
    # the 15 states and an initial one the Cassandra parser adds
    assert factory.pomdp.nr_states == 16


def test_the_result_is_exported(run_paynt, tmp_path):
    run_paynt("tests/dt-maze", "--tree-depth", "1", "--export-synthesis", str(tmp_path / "new" / "tree"))
    # the .png needs the program dot
    assert {path.name for path in (tmp_path / "new").iterdir()} - {"tree.png"} == {"tree.dot", "tree.json", "tree.txt"}
    assert json.loads((tmp_path / "new" / "tree.json").read_text())["success"]


def test_version_needs_no_project():
    result = CliRunner().invoke(paynt.cli.paynt_run, ["--version"])
    assert result.exit_code == 0
    assert result.output == f"Paynt {paynt.version()}\n"


def test_profiling_prints_the_share_of_the_most_expensive_calls(run_paynt):
    _folder, output = run_paynt("tests/smpmc-tiny", "--engine", "onebyone", "--profiling")
    lines = [line for line in output.splitlines() if re.match(r"\d+\.\d\s* %  \S", line)]
    shares = [float(line.split("%")[0]) for line in lines]
    assert 0 < len(shares) <= 10
    # the time spent in each call itself, so together at most the whole run (up to rounding)
    assert shares == sorted(shares, reverse=True)
    assert 0 < shares[0] and sum(shares) <= 100.5
    # a Python function by its file and line, a built-in by its name
    assert any(re.search(r"\.py:\d+\(\w+\)$", line) for line in lines)
    assert any("<built-in method" in line for line in lines)
    assert not any("~:" in line or "None" in line for line in lines)


def test_conditional_parameters_per_phase_give_a_copy_of_x_for_after_the_condition(run_paynt, caplog):
    """In models/tests/conditional, x=0 first and then x=1 after the condition always reaches the goal."""
    caplog.set_level("INFO")
    run_paynt("tests/conditional", "--conditional-parameters", "per-phase", "--conditional-algorithm", "restart")
    assert "optimum: 1.0" in caplog.text
    assert "x=0, x@condition=1" in caplog.messages


def test_a_run_reports_the_checks_stopped_by_the_iteration_cap(run_paynt, caplog):
    caplog.set_level("INFO")
    cap = paynt.specification.property.Property.max_minmax_iterations
    paynt.specification.property.Property.max_minmax_iterations = 1
    try:
        run_paynt("tests/time-energy", "--props", "optimality.props", "--engine", "ar")
    finally:
        paynt.specification.property.Property.max_minmax_iterations = cap
        paynt.specification.property.Property.initialize()
    assert re.search(r"MDP checks stopped at the iteration cap \(1 iterations\) before converging: \d+ of \d+", caplog.text)


def test_a_run_stopped_by_sigint_reports_and_exits_with_130(monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
    catching = paynt.utils.timer.Interrupt.catching

    @contextlib.contextmanager
    def sigint_at_once():
        with catching():
            os.kill(os.getpid(), signal.SIGINT)
            yield

    monkeypatch.setattr(paynt.utils.timer.Interrupt, "catching", sigint_at_once)
    result = CliRunner().invoke(paynt.cli.paynt_run, [os.path.join(paynt_models_dir, "tests/time-energy")])
    assert result.exit_code == 130
    assert "feasible: unknown (search stopped early)" in caplog.text


@pytest.mark.parametrize(("args", "caught"), [([], True), (["--storm-pomdp"], False)])
def test_sigint_is_caught_unless_saynt_runs(monkeypatch, args, caught):
    """SAYNT does not stop at a first SIGINT, so a SIGINT aborts it at once."""
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
    handler = signal.getsignal(signal.SIGINT)
    seen = []

    class Synthesizer:
        def run(self, optimum_threshold):
            seen.append(signal.getsignal(signal.SIGINT) is not handler)

    monkeypatch.setattr(paynt.api, "get_synthesizer", lambda *args: Synthesizer())
    result = CliRunner().invoke(paynt.cli.paynt_run, [os.path.join(paynt_models_dir, "tests/pomdp-maze"), *args])
    assert result.exit_code == 0, repr(result.exception)
    assert seen == [caught]


class TestAnErrorInTheInput:
    """Becomes a click error, which click shows as its message, as a wrong option, without a traceback."""

    def error(self, monkeypatch, *args):
        monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", None)
        # click returns the error instead of printing it, so the test does not depend on how the terminal shows it
        result = CliRunner().invoke(paynt.cli.paynt_run, [str(arg) for arg in args], standalone_mode=False)
        assert isinstance(result.exception, click.ClickException), repr(result.exception)
        return result.exception.message

    def test_an_unsupported_option(self, monkeypatch):
        message = self.error(monkeypatch, os.path.join(paynt_models_dir, "tests/time-energy"), "--engine", "cegis", "--exact")
        assert "CEGIS (also inside hybrid) does not support exact synthesis" in message

    def test_a_sketch_that_does_not_parse_says_where(self, monkeypatch, tmp_path):
        (tmp_path / "sketch.templ").write_text("dtmc\nmodule m\n s : [0..1] init 0;\n [] s=0 -> (s=1);\nendmodule\n")
        (tmp_path / "sketch.props").write_text("P=? [F s=1]\n")
        assert "Parsing error at 4:11" in self.error(monkeypatch, tmp_path)

    def test_dtnest_has_no_hybrid_engine(self, monkeypatch):
        message = self.error(monkeypatch, os.path.join(paynt_models_dir, "tests/dt-orchard"), "--engine", "hybrid", "--dtnest")
        assert message == "--dtnest supports engine 'onebyone', 'ar', 'cegis' or 'smpmc', got 'hybrid'"

    @pytest.mark.parametrize(
        ("project", "args", "expected"),
        [
            ("tests/smpmc-tiny", ["--fsc-synthesis"], "--fsc-synthesis does not apply to a Markov chain sketch, only to a POMDP, a Dec-POMDP or a POSMG"),
            ("tests/smpmc-tiny", ["--dtnest"], "--dtnest does not apply to a Markov chain sketch, only to an MDP without holes (decision-tree synthesis)"),
            (
                "tests/smpmc-tiny",
                ["--tree-depth", "1"],
                "--tree-depth does not apply to a Markov chain sketch, "
                "only to an MDP without holes (decision-tree synthesis) or a POMDP given --tree-depth (decision-tree synthesis)",
            ),
            (
                "tests/dt-orchard",
                ["--fsc-memory-size", "2"],
                "--fsc-memory-size does not apply to an MDP without holes (decision-tree synthesis), "
                "only to a POMDP, a Dec-POMDP, a POSMG or a POMDP given --tree-depth (decision-tree synthesis)",
            ),
            (
                "tests/dt-pomdp",
                ["--tree-depth", "1", "--posterior-aware"],
                "--posterior-aware does not apply to a POMDP given --tree-depth (decision-tree synthesis), only to a POMDP",
            ),
            (
                "tests/dt-pomdp",
                ["--tree-depth", "1", "--fsc-synthesis"],
                "--fsc-synthesis does not apply to a POMDP given --tree-depth (decision-tree synthesis), only to a POMDP, a Dec-POMDP or a POSMG",
            ),
            ("tests/pomdp-maze", ["--forall", "A"], "--forall does not apply to a POMDP, only to a Markov chain sketch or an MDP sketch (a family of MDPs)"),
            ("tests/smpmc-tiny", ["--policy-tree"], "--policy-tree does not apply to a Markov chain sketch, only to an MDP sketch (a family of MDPs)"),
            ("tests/pomdp-maze", ["--storm-pomdp"], "--storm-pomdp runs SAYNT, which synthesizes FSCs: it needs --fsc-synthesis"),
            ("tests/pomdp-maze", ["--storm-options", "cutoff"], "--storm-options applies only together with --storm-pomdp"),
            ("tests/smpmc-tiny", ["--costs-threshold", "3"], "--costs-threshold applies only together with --constraint costs"),
            ("tests/mdp-family-rocks-4-2", ["--mdp-discard-unreachable-choices"], "--mdp-discard-unreachable-choices applies only together with --policy-tree"),
        ],
    )
    def test_an_option_that_does_not_apply(self, monkeypatch, project, args, expected):
        assert self.error(monkeypatch, os.path.join(paynt_models_dir, project), *args) == expected

    @pytest.mark.parametrize(
        ("project", "args", "expected"),
        [
            ("tests/pomdp-maze", ["--fsc-synthesis", "--storm-pomdp", "--engine", "smpmc"], "SAYNT (--storm-pomdp) does not support engine 'smpmc'"),
            ("tests/mdp-family-rocks-4-2", ["--policy-tree", "--engine", "smpmc"], "the policy tree (--policy-tree) does not support engine 'smpmc'"),
            (
                "tests/smpmc-tiny",
                ["--constraint", "costs", "--costs-threshold", "3", "--engine", "ar"],
                "AR (also inside hybrid) does not support --constraint",
            ),
            ("tests/smpmc-tiny", ["--engine", "ar", "--smpmc-verify-robust"], "--smpmc-verify-robust verifies a robust result of SMPMC"),
            # --method is the old name of --engine
            ("tests/dt-orchard", ["--method", "hybrid", "--dtnest"], "--dtnest supports engine"),
            ("tests/smpmc-tiny", ["--engine", "smpmc", "--ar-search", "dfs"], "--ar-search does not apply to engine 'smpmc', whose search does not read it"),
            ("tests/smpmc-tiny", ["--engine", "hybrid", "--ar-search", "dfs"], "--ar-search does not apply to hybrid"),
            ("tests/mdp-family-rocks-4-2", ["--no-ar-binary-split"], "--ar-binary-split does not apply to AR (robust)"),
            ("tests/mdp-family-rocks-4-2", ["--policy-tree", "--ar-search", "dfs"], "--ar-search does not apply to the policy tree (--policy-tree)"),
            ("tests/dt-orchard", ["--no-ar-harmonization"], "--ar-harmonization does not apply to AR (decision tree)"),
        ],
    )
    def test_an_engine_that_cannot_run_it(self, monkeypatch, project, args, expected):
        assert self.error(monkeypatch, os.path.join(paynt_models_dir, project), *args).startswith(expected)
