---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# The search engines

PAYNT has four search engines. They answer the same question and differ in how they rule out designs:

- `ar` (abstraction refinement, the default) checks an MDP that stands for a whole set of designs, and splits the set if needed;
- `cegis` checks one design, and rules out all designs that fail for the same reason;
- `hybrid` combines `ar` and `cegis`;
- `smpmc` lets an SMT solver pick the designs, and rules out sets of them by model checking while it does.

```{code-cell} python3
import paynt

ENGINES = ["ar", "cegis", "hybrid", "smpmc"]

problem = paynt.load("../models/sender", props="optimal.props")
for engine in ENGINES:
    print(f"{engine:<6} {paynt.synthesize(problem, engine=engine).value:.4f}")
```

`paynt.synthesize` makes a synthesizer and runs it. To look at the search itself, do these two steps yourself, for example to count the models that were checked. The
sketch has 96 designs:

```{code-cell} python3
mdps, chains = [], []
for engine in ENGINES:
    synthesizer = paynt.get_synthesizer(problem.factory, problem.task, engine)
    synthesizer.run()
    mdps.append(synthesizer.stat.iterations_mdp or 0)
    chains.append(synthesizer.stat.iterations_dtmc or 0)
```

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

figure, axes = plt.subplots(figsize=(6, 2))
axes.barh(ENGINES, mdps, height=0.5, color="#257de0", edgecolor="white", label="MDPs (sets of designs)")
axes.barh(ENGINES, chains, left=mdps, height=0.5, color="#f47230", edgecolor="white", label="Markov chains (single designs)")
for row, total in enumerate(map(sum, zip(mdps, chains))):
    axes.text(total + 1, row, total, va="center")
axes.invert_yaxis()
axes.set_xlabel("models checked")
axes.spines[["top", "right"]].set_visible(False)
axes.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
```

The numbers say little about the time, as the models differ in size. Which engine is fastest depends on the problem. `ar` is a good first choice. `smpmc` and `cegis`
also take [general colorings](03-colored-mdps.md) and constraints on the parameters.

## On the command line

    paynt examples/models/sender --props optimal.props --engine smpmc
