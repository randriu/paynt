"""Runs the code of every notebook in examples/."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

# notebook -> pieces of its output
EXPECTED = {
    "basics/01-synthesize-from-a-sketch.md": ["True {'POWER_FIRST': 3, 'POWER_RETRY': 3, 'WAIT': 0}", "4.5555", "False None", '"assignment": {'],
    "basics/02-engines.md": ["ar     4.5556", "cegis  4.5556", "hybrid 4.5556", "smpmc  4.5556"],
    "basics/03-colored-mdps.md": [
        "8.8889\n",
        "10.8889 {'sign0': 'fast', 'sign1': 'fast', 'sign2': 'slow'}",
        "9.7778 {'first': 4, 'last': 4}",
    ],
    "basics/04-pomdps.md": ["1 memory nodes: right with probability 0.5", "2 memory nodes: right with probability 1.0", "right with probability 1.0, with 2"],
    "basics/05-decision-trees.md": ["depth 1: 114.81 steps", "depth 2: 20.95 steps"],
    "basics/06-families.md": ["one policy for all environments: True", "!closed, !turned, x=2      cross", "one policy for all environments: False"],
    "use-cases/beacons.md": [
        "1 beacons, 2 observation classes: impossible\n",
        "2 beacons, 4 observation classes: impossible\n",
        "3 beacons, 8 observation classes: 3.1111 steps\n",
    ],
    "use-cases/drone.md": ["one program for all conditions: False", "3 programs cover 30 of 36 conditions"],
    "use-cases/heart-disease.md": ["expected cost: 144.29 - proven optimal: True", "expected cost: 123.25 - proven optimal: True"],
    "use-cases/plants.md": ["depth 3: depth", "dtNESt: depth"],
}


def test_every_notebook_is_listed():
    assert set(EXPECTED) == {path.relative_to(EXAMPLES).as_posix() for path in EXAMPLES.glob("*/*.md")}


@pytest.mark.parametrize("notebook", EXPECTED)
def test_notebook_runs(notebook):
    path = EXAMPLES / notebook
    code = "\n".join(re.findall(r"^```\{code-cell\} python3\n(?::tags:[^\n]*\n)?(.*?)^```$", path.read_text(), re.MULTILINE | re.DOTALL))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-c", code], cwd=path.parent, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for expected in EXPECTED[notebook]:
        assert expected in result.stdout
