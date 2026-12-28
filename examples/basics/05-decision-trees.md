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

# Decision trees for MDPs

The optimal policy of an MDP is a table with one action per state. A small decision tree over the state variables is easier to read, and PAYNT finds the best one of a
given depth. The MDP here is a maze ([sketch.templ](../../models/tests/dt-maze/sketch.templ)), and a policy should reach the exit in as few steps as possible.

```{code-cell} python3
import paynt

for depth in [1, 2]:
    problem = paynt.load("../../models/tests/dt-maze", tree_depth=depth)
    result = paynt.synthesize(problem, timeout=60)
    print(f"depth {depth}: {result.value:.2f} steps")
    print(result.tree.to_string())
```

A picture of the tree:

```{code-cell} python3
result.to_graphviz()
```

If a good tree has to be deep, this search takes too long. Then use dtNest, see [the plants example](../use-cases/plants.md).

## On the command line

    paynt models/tests/dt-maze --tree-depth 2 --export-synthesis maze
