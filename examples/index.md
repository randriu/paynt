# PAYNT

PAYNT finds probabilistic programs and policies that provably meet a probabilistic specification. You give it a model with open choices and a property, such as "reach the goal with
probability at least 0.9" or "at the lowest expected cost". It gives you the choices that satisfy it, or a proof that there are none.

The open choices can be the values of parameters in a probabilistic program, the actions of a finite-state controller for a POMDP, the tests of a decision tree, or a policy
for a whole family of environments. PAYNT uses the model checker [Storm](https://www.stormchecker.org).

## Install

    git clone https://github.com/randriu/paynt.git
    cd paynt
    pip install .

These pages describe the newest version, and their models are in the repository. `pip install paynt` installs the last release instead. See
[the repository](https://github.com/randriu/paynt) for more ways to install PAYNT.

## First steps

This looks for the best decision tree of depth 2 for a small maze, and saves it with a picture:

```python
import paynt

problem = paynt.load("examples/models/maze", tree_depth=2)
result = paynt.synthesize(problem, timeout=60)
print(result.value)
print(result.tree.to_string())
result.export("maze")
```

The same on the command line:

    paynt examples/models/maze --tree-depth 2 --export-synthesis maze

The pages on the left are notebooks. **Basics** shows one feature at a time, and **Use cases** solves four concrete problems. Start with
[Synthesize from a sketch](basics/01-synthesize-from-a-sketch.md).

```{toctree}
:hidden:
:caption: Basics

basics/01-synthesize-from-a-sketch
basics/02-engines
basics/03-colored-mdps
basics/04-pomdps
basics/05-decision-trees
basics/06-families
```

```{toctree}
:hidden:
:caption: Use cases

use-cases/heart-disease
use-cases/beacons
use-cases/plants
use-cases/drone
```
