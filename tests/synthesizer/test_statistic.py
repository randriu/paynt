import types

import paynt.synthesizer.statistic


def test_the_status_of_a_family_of_more_than_10_to_308_designs_has_an_estimate():
    task = types.SimpleNamespace(specification=types.SimpleNamespace(optimality=None))
    synthesizer = types.SimpleNamespace(colored_mdp=None, task=task, explored=10**90)
    stat = paynt.synthesizer.statistic.Statistic(synthesizer)
    stat.parameter_space_size = 10**400
    stat.synthesis_timer = types.SimpleNamespace(read=lambda: 200.0)
    assert "estimated" in stat.status()
