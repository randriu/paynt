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

A patient may have one of two heart diseases, or both. The doctor does not see which, only the results of tests (EKG, stress test and angiogram) and whether
the patient is cured. Tests and treatments cost money, and treating without any test is heavily penalized. Which tests and treatments, in which order, cure
the patient at the lowest expected cost?

This is a POMDP, and its solution is a finite-state controller (FSC): a few memory nodes, each with a rule for the next action and the next node.
[Azeem et al.](https://arxiv.org/abs/2411.13365) make such controllers readable: they take a finished FSC and *learn* a decision tree for each of its tables.
PAYNT *searches* for the trees directly. You choose how large they may be, and PAYNT finds the best controller of that size.

The model ([heart-disease.prism](../models/heart-disease/heart-disease.prism)) describes the same problem as theirs, with the same tests, treatments and
costs. The only difference: in theirs, the controller also has to start the treatment and to end it after the cure, and here both happen by themselves. Since those are the only available actions in those states we don't need to represent them in the final policy.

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

Only the EKG decides anything here: the PCTA follows whatever the stress test says. Patients without a disease leave at once, so everyone still in treatment
is sick, even if all tests are negative. The stress test is done only because the model penalizes a PCTA without a stress test or an angiogram, whatever their
results. The last model on this page changes that.

## Searching or learning?

Azeem et al. start from a finished controller: Storm computes it, and then their tools turn each of its tables into a tree that gives exactly the same
answers. This makes the controller readable, but its cost stays the one that Storm found. PAYNT searches for a controller that is readable from the start.

We ran [their tools](https://doi.org/10.5281/zenodo.17313689) on this model. (Storm needs to see the cure, which does not help the controller, as nothing
happens after it.) With the settings of the paper, the trees have 19 decision nodes in total. If Storm explores more, the controller gets cheaper, but also larger:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

controllers = [
    ("PAYNT, 1 node, 1 test", 144.29, "#257de0"),
    ("PAYNT, 2 nodes, 2 tests", result.value, "#257de0"),
    ("Storm + learned trees, 3 nodes, 19 tests", 124.83, "#f47230"),
    ("Storm + learned trees, 8 nodes, 41 tests", 122.71, "#f47230"),
]
figure, axes = plt.subplots(figsize=(6, 2.2))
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
| Storm + learned trees, default settings | 3 | 19 | 124.83 |
| Storm + learned trees, more exploration (`--size-threshold 100000`) | 8 | 41 | 122.71 |
| PAYNT, a tree of depth 1 per node | 2 | **2** | 123.25 |
| PAYNT, no trees and no limit on the tables, best after 40 s | 2 | - | 122.98 |

The learned trees have to reproduce every entry of a table that was never meant to be simple, including actions chosen at random, such as "PCTA with
probability 0.68, else medicine". The search looks for a good controller among the simple ones only. That is a much smaller space, so PAYNT can also prove
that no other controller of this shape is better.

## When the doctor cannot see the cure

In the previous exmaple, the doctor always knew who is still sick, which makes the problem much more simple. In the [original
problem](https://people.cs.pitt.edu/~milos/research/AIMJ-2000.pdf) of Hauskrecht and Fraser, the disease stays hidden and nothing tells the doctor that the
patient is cured. We therefore consider a second model ([heart-disease-hidden.prism](../models/heart-disease-hidden/heart-disease-hidden.prism)). The cured status of the patient is hidden, and
the doctor decides when to send the patient home. Sending a sick patient home costs 1000. The chest pain, which the doctor sees in the
model of Azeem et al., is hidden as well, because its end would give the cure away.

The question is now when to test, when to treat and when to stop. Three options of the first model do not help to answer it, so we leave them out:

- **Waiting** cures nobody and can cause complications.
- **CABG**, a surgery, costs 300. Two PCTAs cost 200 and work more often.
- **The angiogram** costs twice as much as the stress test, can cause complications, and is no better at finding either disease.

We also tried the model with all options. The controllers that Storm finds there never wait and never do an angiogram, and they do a CABG for fewer than 1 in
100 patients. A controller without these options costs the same in both models, and with all options neither tool found a cheaper one than here. Fewer options
also make the search much faster, so we can treat this information as an outside expert knowledge.

The doctor has to remember more now, so we use three memory nodes. We do not need a proof that no other controller is better, only a good controller, so we
stop after three minutes. WE use the engine [smpmc](../basics/02-engines.md) here as it performed better in this case.

```{code-cell} python3
problem = paynt.load("../models/heart-disease-hidden", tree_depth=1, memory_size=3, fsc_with_trees=True)
result = paynt.synthesize(problem, engine="smpmc", timeout=180)
print(result.to_text())
print("expected cost:", round(result.value, 2), "- proven optimal:", result.stopped_by is None)
```

```{code-cell} python3
result.to_graphviz()
```

Start from node 0:

1. Do an EKG.
2. If it is positive, give medicine and go back to 1.
3. If it is negative, do the stress test.
4. If that is negative too, send the patient home. Otherwise do a PCTA and go back to 3.

The plan is close to the one of the first model, but now every test has a purpose: the EKG shows whether the medicine worked, and the stress test whether a
PCTA is needed and whether it worked. About 2 of 100 patients still go home sick, because both tests can miss a disease.

We ran the tools of Azeem et al. on this model as well:

| Controller | Memory nodes | Tests in all trees | Expected cost | Sent home sick |
|---|---|---|---|---|
| Storm + learned trees, settings of the paper | 3 | 12 | 319.76 | 11.5 % |
| Storm + learned trees, `--size-threshold 100000` | 9 | 46 | 253.91 | 5.0 % |
| Storm + learned trees, `--size-threshold 1000000` | 16 | 89 | 238.33 | 4.0 % |
| Storm + learned trees, `--size-threshold 5000000` | 26 | 133 | 232.26 | 3.3 % |
| Storm + learned trees, `--size-threshold 20000000` | 34 | 172 | 228.97 | 2.8 % |
| PAYNT, a tree of depth 1 per node, best after 3 minutes | 3 | **2** | **226.98** | 2.2 % |

Storm is fast: it needs a second for the controller in the second row, and four minutes for the one in the fifth. Its controllers get cheaper with more
exploration, but also larger.

## On the command line

    paynt examples/models/heart-disease --tree-depth 1 --fsc-memory-size 2 --fsc-with-trees --export-synthesis heart
    paynt examples/models/heart-disease-hidden --tree-depth 1 --fsc-memory-size 3 --fsc-with-trees --engine smpmc --timeout 180 --export-synthesis heart-hidden
