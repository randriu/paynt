# Examples

Short notebooks that show how to use PAYNT from Python, with the matching command at the end of most of them. They are written in Markdown, and the website of PAYNT is
built from them, with all outputs and pictures (see [docs](../docs)).

To run them yourself, convert them to Jupyter notebooks with [Jupytext](https://jupytext.readthedocs.io):

    pip install jupytext jupyterlab matplotlib
    jupytext --to ipynb examples/basics/*.md examples/use-cases/*.md

They use the PAYNT that is installed, so make sure you have paynt installed e.g. by running `pip install paynt` first.

Run a notebook in its own folder, as it reads its model by a relative path. The models are in [models](models), or in [models/tests](../models/tests).

## Basics

| Notebook | Content |
|---|---|
| [Synthesize from a sketch](basics/01-synthesize-from-a-sketch.md) | load a sketch, search, read and save the result |
| [The search engines](basics/02-engines.md) | the same problem with every engine |
| [Build your own colored MDP](basics/03-colored-mdps.md) | choose which policies of an MDP to search, with a standard and a general coloring |
| [Controllers for POMDPs](basics/04-pomdps.md) | finite-state controllers with a fixed or a growing memory |
| [Decision trees for MDPs](basics/05-decision-trees.md) | the best tree of a given depth |
| [Families of MDPs](basics/06-families.md) | one policy for all environments, or a policy tree |

## Use cases

| Notebook | Question | Features |
|---|---|---|
| [A controller that a doctor can read](use-cases/heart-disease.md) | Which tests and treatments, in which order? | finite-state controllers made of decision trees |
| [Where to put the beacons?](use-cases/beacons.md) | Which sensors does a robot need, and how does it use them? | general colorings |
| [Which plant to water today?](use-cases/plants.md) | What is a short rule that is almost optimal? | dtNESt |
| [How many flight programs does a drone need?](use-cases/drone.md) | Which policy works under which conditions? | families of MDPs, policy trees |

PAYNT logs what it does with Python's `logging` module. To see it, add `logging.basicConfig(level=logging.INFO)`.

## Going deeper

The notebooks use the functions of [paynt/api.py](../paynt/api.py), an easy layer for the common tasks: `load`, `from_model` or `from_coloring` make a problem, and
`synthesize` solves it. Everything below it can be used as a library too. A problem has its `factory`, which makes the colored MDPs, and its `task`, with the
specification and the settings. `paynt.get_synthesizer` gives the synthesizer for them, as in [the notebook about the engines](basics/02-engines.md).
