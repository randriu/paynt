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

# How many flight programs does a drone need?

A drone delivers parcels, either straight across a lake, where the wind may hold it back, or through a longer valley with a charging station. The battery, the
parcel and the wind differ from flight to flight. For which conditions is there a flight program that delivers with probability 0.9, and how many programs are
needed to cover them all?

This is a family of MDPs. The holes of [sketch.templ](../models/drone/sketch.templ) describe the *conditions*, which the drone knows before it takes off but
cannot choose them.

```{code-cell} python3
import paynt

problem = paynt.load("../models/drone")
```

## One program for everything?

By default, PAYNT looks for one policy that works for the whole family. There is none:

```{code-cell} python3
result = paynt.synthesize(problem, timeout=60)
print("one program for all conditions:", result.success)
```

## A policy tree

Another view would be to compute a program for each of the 36 conditions. A policy tree needs far fewer: it splits the conditions only where one policy cannot
serve all of them, and it reuses policies between branches.

```{code-cell} python3
result = paynt.synthesize(problem, policy_tree=True, timeout=60)
tree = result.policy_tree
print(f"{len(tree.policies)} programs cover {sum(leaf.parameter_space.size for leaf in tree.collect_sat())} of 36 conditions\n")
for leaf in tree.collect_leaves():
    print("program", leaf.policy_index if leaf.sat else "none", "for", leaf.parameter_space)
```

```{code-cell} python3
result.to_graphviz()
```

The same as a map of all conditions:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#00b894"]
WINDS, BATTERIES, WEIGHTS = [0, 2, 4, 6], [6, 9, 12], [0, 2, 4]
figure, panels = plt.subplots(1, 3, figsize=(9, 2.4), sharey=True)
for leaf in tree.collect_leaves():
    conditions = leaf.parameter_space
    values = {name: conditions.option_values(p, conditions.parameter_options(p)) for p, name in enumerate(conditions.parameter_to_name)}
    for weight in values["WEIGHT"]:
        for battery in values["BATTERY"]:
            for wind in values["WIND"]:
                cell = (WINDS.index(wind) - 0.5, BATTERIES.index(battery) - 0.5)
                color = COLORS[leaf.policy_index] if leaf.sat else "#d9d9d9"
                axes = panels[WEIGHTS.index(weight)]
                axes.add_patch(plt.Rectangle(cell, 1, 1, facecolor=color, edgecolor="white", linewidth=2))
                axes.text(cell[0] + 0.5, cell[1] + 0.5, leaf.policy_index if leaf.sat else "none", ha="center", va="center")
for axes, weight in zip(panels, WEIGHTS):
    axes.set(xlim=(-0.5, 3.5), ylim=(-0.5, 2.5), title=f"parcel of weight {weight}", xlabel="wind")
    axes.set_xticks(range(4), WINDS)
    axes.set_yticks(range(3), BATTERIES)
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)
panels[0].set_ylabel("battery")
plt.show()
```

How to read it:

- **Program 2** is for the two larger batteries, with every parcel and in every wind. It flies through the valley, which is sheltered, mostly at full power, and
  charges on the way.
- **Program 1** is for the small battery and the lightest parcel. It also takes the valley, but it saves energy, and reaches the charging station with the last
  unit of its battery.
- **Program 0** is for the small battery and a heavier parcel. The valley is too far then, so it crosses the lake, which only works in calm weather.
- For the last 6 conditions, a small battery, a heavier parcel and wind, there is no program at all. This is a proof, not a failed search.

Every program is guaranteed to deliver with probability at least 0.9 in all the conditions of its leaves.

## On the command line

With `--export-synthesis`, PAYNT also writes the tree with its policies as JSON, and a picture of the tree.

    paynt examples/models/drone --policy-tree --export-synthesis drone
