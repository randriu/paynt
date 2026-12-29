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

# Which plant to water today?

You are away for two weeks, and a neighbour waters one plant a day. The cactus dries slowly, the fern almost every day. A plant that dries out completely dies.
What should the neighbour do so that all four plants survive?

This is an MDP, and Storm computes the optimal policy at once. But that policy is a table with thousands of rows, and the neighbour wants a short note. A decision
tree is such a note, if it is small. This notebook compares three ways to get one, on the model in [sketch.templ](../models/plants/sketch.templ).

```{code-cell} python3
import paynt

PLANTS = "../models/plants"

def describe(name, result):
    print(f"{name}: depth {result.tree.get_depth()}, {len(result.tree.collect_nonterminals())} decision nodes, all plants survive with {result.value:.3f}")
```

## Search up to a depth

PAYNT can search for the best tree of a given depth. Here that does not work: a good tree has to ask about every plant, so it is deep, and there are far too many
deep trees. After 10 s, the plants still have hardly any chance.

```{code-cell} python3
result = paynt.synthesize(paynt.load(PLANTS, tree_depth=3), timeout=10)
describe("depth 3", result)
```

## Start from the optimal policy

dtNESt goes the other way. It turns the optimal policy into a tree, which is large, and then replaces one subtree after another by a smaller one, as long as the
whole tree stays good enough. Here it may lose 5 % of the performance compared to the optimal policy.

```{code-cell} python3
result = paynt.synthesize(paynt.load(PLANTS, error_threshold=0.05), dtnest=True, timeout=10)
describe("dtNESt", result)
```

```{code-cell} python3
result.to_graphviz()
```

This is one random fortnight with this tree. The number is the water level of a plant in the morning, and the frame marks the plant that gets water:

```{code-cell} python3
:tags: [hide-input]

import random

import matplotlib.pyplot as plt

PLANTS_DRY = {"cactus": 0.3, "ivy": 0.5, "rose": 0.7, "fern": 0.9}  # with this probability, a plant dries by one level in a day
FULL, DAYS = 4, 14

def decide(node, state):
    """The action of an exported tree."""
    while "variable" in node:
        node = node["then"] if state[node["variable"]] <= node["at_most"] else node["else"]
    return node["action"]

random.seed(1)
tree = result.to_json()["tree"]
levels = dict.fromkeys(PLANTS_DRY, FULL)
figure, axes = plt.subplots(figsize=(8, 2.4))
for day in range(DAYS + 1):
    watered = decide(tree, {"day": day, **levels}).removeprefix("water_") if day < DAYS else None
    for row, plant in enumerate(PLANTS_DRY):
        axes.add_patch(plt.Rectangle((day - 0.5, row - 0.5), 1, 1, facecolor=plt.cm.Blues(levels[plant] / FULL * 0.6), edgecolor="white", linewidth=2))
        axes.text(day, row, levels[plant], ha="center", va="center")
        if plant == watered:
            axes.add_patch(plt.Rectangle((day - 0.4, row - 0.4), 0.8, 0.8, fill=False, edgecolor="#f47230", linewidth=2))
    if watered is not None:
        levels[watered] = FULL
        levels = {plant: level - (random.random() < PLANTS_DRY[plant]) for plant, level in levels.items()}
axes.set(xlim=(-0.5, DAYS + 0.5), ylim=(3.5, -0.5), xticks=range(DAYS + 1), xlabel="day")
axes.set_yticks(range(4), PLANTS_DRY)
axes.tick_params(length=0)
axes.spines[:].set_visible(False)
plt.show()
```

The note for the neighbour: *first save any plant that is about to die, the thirstiest first; otherwise water one that is getting dry.*

| Method | Decision nodes | Depth | All plants survive with |
|---|---|---|---|
| random plant every day | - | - | 0.002 |
| search up to depth 3 (10 s, unfinished) | 4 | 3 | 0.003 |
| the optimal policy as a tree | 133 | 16 | 0.896 |
| **dtNESt**, 5 % allowed, found after 4 s | **10** | 7 | 0.855 |

The optimal tree is large because it also settles all the cases where the choice hardly matters. dtNESt gives up a little there, and keeps the rule.

## On the command line

    paynt examples/models/plants --dtnest --dtnest-error-threshold 0.05 --export-synthesis plants
