# Examples

Short notebooks that show how to use PAYNT from Python, with the matching command at the end of most of them. They are Markdown files that
[Jupytext](https://jupytext.readthedocs.io) opens as Jupyter notebooks, the format that the [stormpy documentation](https://moves-rwth.github.io/stormpy/) uses:

    pip install jupytext jupyterlab
    jupytext --to ipynb examples/basics/*.md examples/use-cases/*.md

Run a notebook in its own folder, as it reads its model by a relative path. The models are in [models](models), or in [models/tests](../models/tests).

## Basics

| Notebook | Content |
|---|---|
| [Synthesize a sketch](basics/01-synthesize-a-sketch.md) | load a sketch, search, read and save the result |
| [The five engines](basics/02-engines.md) | the same problem with every search method |
| [Build your own colored MDP](basics/03-colored-mdps.md) | choose which policies of an MDP to search, with a standard and a general coloring |
| [Controllers for POMDPs](basics/04-pomdps.md) | finite-state controllers with a fixed or a growing memory |
| [Decision trees for MDPs](basics/05-decision-trees.md) | the best tree of a given depth |
| [Families of MDPs](basics/06-families.md) | one policy for all environments, or a policy tree |

## Use cases

| Notebook | Question | Features |
|---|---|---|
| [A controller that a doctor can read](use-cases/heart-disease.md) | Which tests and treatments, in which order? | finite-state controllers made of decision trees |
| [Where to put the beacons?](use-cases/beacons.md) | Which sensors does a robot need, and how does it use them? | general colorings |
| [Which plant to water today?](use-cases/plants.md) | What is a short rule that is almost optimal? | dtNest |
| [How many flight programs does a drone need?](use-cases/drone.md) | Which policy works under which conditions? | families of MDPs, policy trees |

PAYNT logs what it does with Python's `logging` module. To see it, add `logging.basicConfig(level=logging.INFO)`.
