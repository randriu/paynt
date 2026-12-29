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

# A controller that a doctor can read

A patient may have one of two heart diseases, or both. The doctor sees only test results: EKG, stress test and angiogram. Tests and treatments cost money, and
treating without a diagnosis is heavily penalized. Which tests and treatments, in which order, cure the patient at the lowest expected cost?

This is a POMDP, and its solution is a finite-state controller (FSC): a few memory nodes, each with a rule for the next action and the next node.
[Azeem et al.](https://arxiv.org/abs/2411.13365) make such controllers readable: they take a finished FSC and *learn* a decision tree for each of its tables.
PAYNT *searches* for the trees directly. You choose how large they may be, and PAYNT finds the best controller of that size.

The model is a shorter version of theirs, see [heart-disease.prism](../models/heart-disease/heart-disease.prism).

```{code-cell} python3
import paynt

HEART = "../models/heart-disease"
```

## Without memory

A tree of depth 1 is a single test:

```{code-cell} python3
result = paynt.synthesize(paynt.load(HEART, tree_depth=1), timeout=60)
print(result.to_text())
print("expected cost:", round(result.value, 2))
```

Do the stress test once, then repeat the PCTA (a procedure that widens the artery) until the patient is cured. No policy without memory is cheaper, whatever
its size:

```{code-cell} python3
result = paynt.synthesize(paynt.load(HEART, memory_size=1), timeout=60)
print("expected cost:", round(result.value, 2), "- proven optimal:", result.stopped_by is None)
```

## With two memory nodes

Now each of two memory nodes gets its own tree of depth 1. A leaf says what to do and which node comes next.

```{code-cell} python3
result = paynt.synthesize(paynt.load(HEART, tree_depth=1, memory_size=2, fsc_with_trees=True), timeout=120)
print(result.to_text())
print("expected cost:", round(result.value, 2), "- proven optimal:", result.stopped_by is None)
```

```{code-cell} python3
result.to_graphviz()
```

The first step of the model only draws the patient and takes the controller to node 1, so read it from there:

1. Do an EKG.
2. If it is positive, give medicine and go back to 1.
3. If it is negative, do the stress test, then repeat the PCTA until the patient is cured.

The medicine treats the ischemia, which the EKG detects. The PCTA is left for the disease that the medicine cannot cure.

## Searching or learning?

The controller of the paper, found by Storm, costs 127.04 on this model. It has 4 memory nodes, and the trees learned from it have 34 tests in total:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

controllers = [
    ("PAYNT, 1 node, 1 test", 144.29, "#257de0"),
    ("PAYNT, 2 nodes, 2 tests", result.value, "#257de0"),
    ("Azeem et al., 4 nodes, 34 tests", 127.04, "#f47230"),
]
figure, axes = plt.subplots(figsize=(6, 1.8))
for name, cost, color in controllers:
    axes.barh(name, cost, height=0.5, color=color)
    axes.text(cost + 1, name, f"{cost:.2f}", va="center")
axes.axvline(102, color="#666666", linewidth=1.5, linestyle=(0, (4, 3)))
axes.text(102, -0.6, "102.00, if the doctor saw the disease", ha="center", color="#666666")
axes.invert_yaxis()
axes.set_xlabel("expected cost")
axes.spines[["top", "right"]].set_visible(False)
plt.show()
```

| Controller | Memory nodes | Tests in all trees | Expected cost |
|---|---|---|---|
| FSC of the paper (found by Storm), trees learned afterwards | 4 | 34 (9 of them only detect the start and the end) | 127.04 |
| PAYNT, a tree of depth 1 per node | 2 | **2** | **123.25** |
| PAYNT, no trees and no limit on the tables, best after 40 s | 2 | - | 122.98 |

The learned trees have to reproduce every entry of a table that was never meant to be simple, including actions chosen at random, such as "PCTA with probability
0.57, else medicine". The search looks for a good controller among the simple ones only. That is a much smaller space, so PAYNT can also prove that no other
controller of this shape is better.

## On the command line

    paynt examples/models/heart-disease --tree-depth 1 --fsc-memory-size 2 --fsc-with-trees --export-synthesis heart
