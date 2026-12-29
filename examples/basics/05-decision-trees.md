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
:tags: [hide-input]

import payntbind

# Storm prints a warning for every model check that it stops early, and there are many of them here
payntbind.synthesis.set_loglevel_off()
```

```{code-cell} python3
import paynt

for depth in [1, 2]:
    problem = paynt.load("../../models/tests/dt-maze", tree_depth=depth)
    result = paynt.synthesize(problem, timeout=60)
    print(f"depth {depth}: {result.value:.2f} steps")
    print(result.tree.to_string())
```

A picture of the last tree, and what it does in the maze. The walls are gray, and G is the exit:

```{code-cell} python3
result.to_graphviz()
```

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

def decide(node, state):
    """The action of an exported tree."""
    while "variable" in node:
        node = node["then"] if state[node["variable"]] <= node["at_most"] else node["else"]
    return node["action"]

tree = result.to_json()["tree"]
ARROWS = {"up": "↑", "down": "↓", "right": "→", "left": "←"}
figure, axes = plt.subplots(figsize=(4, 3.2))
for x in range(5):
    for y in range(4):
        is_free = y == 3 or x in (0, 2, 4)
        axes.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="white" if is_free else "#9c9c9c", edgecolor="#d0d0d0"))
        if is_free:
            text = "G" if (x, y) == (2, 0) else ARROWS[decide(tree, {"clk": 1, "x": x, "y": y})]
            axes.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=18)
axes.set(xlim=(0, 5), ylim=(0, 4), aspect="equal", xlabel="x", ylabel="y")
axes.set_xticks([x + 0.5 for x in range(5)], range(5))
axes.set_yticks([y + 0.5 for y in range(4)], range(4))
axes.tick_params(length=0)
plt.show()
```

In the right column, the agent runs into the wall and gets up only when it slips: with depth 2, there is no test left for it. The optimal policy needs 6.89 steps.

If a good tree has to be deep, this search takes too long. Then use dtNESt, see [the plants example](../use-cases/plants.md).

## On the command line

    paynt models/tests/dt-maze --tree-depth 2 --export-synthesis maze
