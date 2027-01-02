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

A model checker finds the best policy of an MDP, which may do anything in any state. A colored MDP is for problems where that is not allowed, as choices in different states
depend on each other.

The MDP here is a corridor of six cells ([corridor.prism](../models/corridor/corridor.prism)). In every cell `x`, the agent walks `slow` or `fast`. Fast takes half the
time, but cells 1 and 4 have a rough floor, where a fast agent may fall and has to start again.
PAYNT works on top of Storm and stormpy, so any stormpy MDP that has state valuations and choice labels will do; `paynt.build_model` makes such a model from a PRISM program.

```{code-cell} python3
import paynt
import stormpy

mdp = paynt.build_model("../models/corridor/corridor.prism")
STEPS = 'R{"time"}min=? [F "goal"]'

values = stormpy.model_checking(mdp, stormpy.parse_properties(STEPS)[0])
print(f"{values.get_value(mdp.initial_states[0]):.4f}")
```

This is the expected time of the best policy, found by Storm. It walks slowly in the two rough cells, and fast in all others.

## One sign for two cells

Now the speed is given by three signs, and each of them holds for two cells. The policy above is no longer possible, as cells 0 and 1 have the same sign.
Every sign is a parameter, and a choice is enabled if the sign of its cell shows its action (note that you can have more complex colorings).
A choice without a color, like the one in the goal, is always enabled.

```{code-cell} python3
space = paynt.ParameterSpace()
for sign in range(3):
    space.add_parameter(f"sign{sign}", ["slow", "fast"])

builder = paynt.ColoringBuilder.for_model(mdp, space)
for cell in range(6):
    for action in ["slow", "fast"]:
        builder.color(builder.choices(action, x=cell), builder.option_is(f"sign{cell // 2}", action))

problem = paynt.from_coloring(mdp, space, builder.build(), STEPS)
problem.to_graphviz()
```

The blue text is the color of a choice. PAYNT searches for the values of the parameters that give the best policy:

```{code-cell} python3
result = paynt.synthesize(problem)
print(f"{result.value:.4f}", result.assignment.to_dict())
```

The first sign says `fast`, although cell 1 is rough: an agent that falls there has not lost much yet. In the picture, the solution is blue:

```{code-cell} python3
problem.to_graphviz(result.assignment)
```

With a parameter for each cell instead, the coloring would allow every policy, and PAYNT would find the same one as Storm.

## One slow zone

A color can also be a formula over several parameters. Here the agent walks slowly in one zone of the corridor and fast outside, and PAYNT decides where the zone begins
and ends. The formula compares the parameters with the cell of the state.

```{code-cell} python3
import z3

space = paynt.ParameterSpace()
space.add_parameter("first", list(range(6)))
space.add_parameter("last", list(range(6)))

builder = paynt.ColoringBuilder.for_model(mdp, space)
first, last, x = builder.parameter("first"), builder.parameter("last"), builder.state_variable("x")
in_zone = z3.And(first <= x, x <= last)
builder.color(builder.choices("slow"), in_zone)
builder.color(builder.choices("fast"), z3.Not(in_zone))

problem = paynt.from_coloring(mdp, space, builder.build(), STEPS)
result = paynt.synthesize(problem, engine="smpmc")
print(f"{result.value:.4f}", result.assignment.to_dict())
```

The best zone is cell 4 alone. A zone with both rough cells would also slow down the two cells between them:

```{code-cell} python3
problem.to_graphviz(result.assignment)
```

The formulas are those of [z3](https://z3prover.github.io/api/html/namespacez3py.html), so they may use `z3.And`, `z3.Or`, `z3.Not` or `z3.If`.
[Placing beacons](../use-cases/beacons.md) shows a larger general coloring.
