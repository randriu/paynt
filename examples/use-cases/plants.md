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

dtNest goes the other way. It turns the optimal policy into a tree, which is large, and then replaces one subtree after another by a smaller one, as long as the
whole tree stays good enough. Here it may lose 5 % of the distance between the optimal and a random policy.

```{code-cell} python3
result = paynt.synthesize(paynt.load(PLANTS, error_threshold=0.05), dtnest=True, timeout=10)
describe("dtNest", result)
```

```{code-cell} python3
result.to_graphviz()
```

The note for the neighbour: *first save any plant that is about to die, the thirstiest first; otherwise water one that is getting dry.*

| Method | Decision nodes | Depth | All plants survive with |
|---|---|---|---|
| random plant every day | - | - | 0.002 |
| search up to depth 3 (10 s, unfinished) | 4 | 3 | 0.003 |
| the optimal policy as a tree | 133 | 16 | 0.896 |
| **dtNest**, 5 % allowed, found after 4 s | **10** | 7 | 0.855 |

The optimal tree is large because it also settles all the cases where the choice hardly matters. dtNest gives up a little there, and keeps the rule.

## On the command line

    paynt examples/models/plants --dtnest --dtnest-error-threshold 0.05 --export-synthesis plants
