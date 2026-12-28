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

# The five engines

PAYNT has five search methods. They answer the same question and differ in how they rule out designs:

- `onebyone` checks every design;
- `ar` (abstraction refinement, the default) checks an MDP that stands for a whole set of designs, and splits the set if needed;
- `cegis` checks one design, and rules out all designs that fail for the same reason;
- `hybrid` combines `ar` and `cegis`;
- `smpmc` lets an SMT solver pick the designs, and rules out sets of them by model checking while it does.

```{code-cell} python3
import paynt

ENGINES = ["onebyone", "ar", "cegis", "hybrid", "smpmc"]

problem = paynt.load("../models/sender", props="optimal.props")
for engine in ENGINES:
    print(f"{engine:<9} {paynt.synthesize(problem, engine=engine).value:.4f}")
```

`paynt.synthesize` makes a synthesizer and runs it. To look at the search itself, do these two steps yourself, for example to count the models that were checked:

```{code-cell} python3
print("engine      MDPs   Markov chains")
for engine in ENGINES:
    synthesizer = paynt.get_synthesizer(problem.factory, problem.task, engine)
    synthesizer.run()
    print(f"{engine:<9} {synthesizer.stat.iterations_mdp or 0:6} {synthesizer.stat.iterations_dtmc or 0:6}")
```

Which one is fastest depends on the problem. `ar` is a good first choice. `smpmc`, `cegis` and `onebyone` also take
[general colorings](03-colored-mdps.md) and constraints on the parameters.

## On the command line

    paynt examples/models/sender --props optimal.props --engine smpmc
