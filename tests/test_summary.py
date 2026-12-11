"""A run prints one synthesis summary, as its last message, also when it makes several searches (#164)."""

import pytest

import paynt.api
import paynt.pomdp.synthesizer_iterative_memory
import paynt.utils.timer

from tests.helpers.models import load_sketch


def run_and_read_the_log(caplog, synthesizer):
    caplog.set_level("INFO")
    result = synthesizer.run()
    messages = [record.getMessage() for record in caplog.records]
    assert sum("Synthesis summary" in message for message in messages) == 1
    assert "Synthesis summary" in messages[-1]
    return result, messages


@pytest.fixture
def global_timer(monkeypatch):
    monkeypatch.setattr(paynt.utils.timer.GlobalTimer, "global_timer", paynt.utils.timer.Timer())


def test_the_tree_depths(caplog, global_timer):
    factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2, "tree_enumeration": True})
    _result, messages = run_and_read_the_log(caplog, paynt.api.get_synthesizer(factory, task))
    assert [message.split(":")[0] for message in messages if message.startswith("tree depth ")] == ["tree depth 0", "tree depth 1", "tree depth 2"]
    summary = messages[-1]
    assert "tree depths searched: 0 to 2" in summary
    assert "optimum: 20.948149" in summary and "tree: depth 2, 3 decision nodes" in summary


def test_dtnest(caplog, global_timer):
    factory, task = load_sketch("tests/dt-maze", task_kwargs={"tree_depth": 2})
    _result, messages = run_and_read_the_log(caplog, paynt.api.get_synthesizer(factory, task, dtnest=True))
    assert "method: dtNESt" in messages[-1] and "subtree searches: " in messages[-1]


def test_the_memory_sizes(caplog, monkeypatch):
    synthesize = paynt.pomdp.synthesizer_iterative_memory.IterativeMemorySynthesizer.synthesize

    def stop_after_memory_size_2(synthesizer, *args, **kwargs):
        assignment = synthesize(synthesizer, *args, **kwargs)
        if synthesizer.current_memory_size == 2:
            monkeypatch.setattr(paynt.utils.timer.Interrupt, "requested", True)
        return assignment

    monkeypatch.setattr(paynt.pomdp.synthesizer_iterative_memory.IterativeMemorySynthesizer, "synthesize", stop_after_memory_size_2)
    factory, task = load_sketch("tests/pomdp-maze")
    result, messages = run_and_read_the_log(caplog, paynt.api.get_synthesizer(factory, task, fsc_synthesis=True))
    assert [message.split(":")[0] for message in messages if message.startswith("memory size ")] == ["memory size 1", "memory size 2"]
    summary = messages[-1]
    assert "memory sizes searched: 1 to 2" in summary and "best controller found with memory size 2" in summary
    # SIGINT came between two searches
    assert result.stopped_by == "SIGINT" and "(search stopped early, not proven optimal)" in summary


def test_the_policy_tree(caplog):
    factory, task = load_sketch("tests/mdp-family-rocks-4-2")
    _result, messages = run_and_read_the_log(caplog, paynt.api.get_synthesizer(factory, task))
    assert "satisfied 81/81 members (100%)\npolicy tree: " in messages[-1]


def test_a_robust_assignment(caplog):
    factory, task = load_sketch("tests/mdp-family-rocks-4-2")
    task.constraint_name = "exists_forall"
    task.forall_pattern = None
    task.verify_robust = True
    _result, messages = run_and_read_the_log(caplog, paynt.api.get_synthesizer(factory, task, method="smpmc"))
    assert any(message.startswith("robust assignment, every member satisfies the specification: ") for message in messages)
    assert "robust assignment: every member satisfies the specification\nrobustness verified by AR: True" in messages[-1]
