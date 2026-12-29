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

# Build your own colored MDP

Every problem that PAYNT's search engines solve is a colored MDP: an MDP, some parameters, and a coloring that says which parameter values enable which choice. Given a PRISM/JANI sketch, PAYNT
builds it from the holes. You can also build it yourself for an MDP that you already have, and decide which policies are worth searching.

The MDP here is a corridor of six cells ([corridor.prism](../models/corridor/corridor.prism)). In every cell `x`, the agent walks `slow` or `fast`.
PAYNT works on top of STORM and stormpy so any stormpy MDP that has state valuations and choice labels will do; `paynt.build_model` makes such a model from a PRISM program.

```{code-cell} python3
import paynt

mdp = paynt.build_model("../models/corridor/corridor.prism")
STEPS = 'R{"time"}min=? [F "goal"]'
```

## One parameter per cell

A choice is enabled if the parameter of its cell has the value of its action (note that you can have more complex colorings). These are all 64 policies without memory. A choice without a color, like the one in the
goal, is always enabled.

```{code-cell} python3
space = paynt.ParameterSpace()
for cell in range(6):
    space.add_parameter(f"cell{cell}", ["slow", "fast"])

builder = paynt.ColoringBuilder.for_model(mdp, space)
for cell in range(6):
    for action in ["slow", "fast"]:
        builder.color(builder.choices(action, x=cell), builder.option_is(f"cell{cell}", action))

problem = paynt.from_coloring(mdp, space, builder.build(), STEPS)
problem.to_graphviz()
```

The blue text is the color of a choice. PAYNT searches for the values of the parameters that give the best policy:

```{code-cell} python3
result = paynt.synthesize(problem)
print(result.value, result.assignment.to_dict())
```

They enable one choice in every cell. In the picture, the solution is blue, and the cells that it never enters are gray:

```{code-cell} python3
problem.to_graphviz(result.assignment)
```

## One threshold

Often you want simpler policies. Here the agent walks fast in the cells below a threshold and slowly from there on. The color is a formula that compares the parameter
with the cell of the state.

```{code-cell} python3
space = paynt.ParameterSpace()
space.add_parameter("threshold", list(range(7)))

builder = paynt.ColoringBuilder.for_model(mdp, space)
threshold, x = builder.parameter("threshold"), builder.state_variable("x")
builder.color(builder.choices("fast"), x < threshold)
builder.color(builder.choices("slow"), x >= threshold)

problem = paynt.from_coloring(mdp, space, builder.build(), STEPS)
result = paynt.synthesize(problem, engine="smpmc")
print(result.value, result.assignment.to_dict())
```

One of these 7 policies is as good as the best of all 64:

```{code-cell} python3
problem.to_graphviz(result.assignment)
```

The formulas are those of [z3](https://z3prover.github.io/api/html/namespacez3py.html), so they may use `z3.And`, `z3.Or`, `z3.Not` or `z3.If`.
[Placing beacons](../use-cases/beacons.md) shows a larger general coloring.
