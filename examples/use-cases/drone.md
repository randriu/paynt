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
cannot choose.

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

The opposite would be to compute a program for each of the 36 conditions. A policy tree needs far fewer: it splits the conditions only where one policy cannot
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

How to read it:

- **Program 2** is for the lightest parcel. It flies through the valley, mostly at full power, and charges only when the battery is low. It works with every
  battery and in every wind, as the valley is sheltered.
- **Program 0** is for a heavier parcel and a good battery. It also takes the valley, but it saves energy and charges early.
- **Program 1** is for a heavier parcel and the small battery. The valley is too far then, so it crosses the lake, which only works in calm weather.
- For the last 6 conditions, a small battery, a heavier parcel and wind, there is no program at all. This is a proof, not a failed search.

Every program is guaranteed to deliver with probability at least 0.9 in all the conditions of its leaves.

## On the command line

With `--export-synthesis`, PAYNT also writes the tree with its policies as JSON, and a picture of the tree.

    paynt examples/models/drone --policy-tree --export-synthesis drone
