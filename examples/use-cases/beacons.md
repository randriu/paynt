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

# Where to put the beacons?

A robot is put down somewhere in a 5x5 room and has to find its way home. It does not know where it is. It only senses which beacons are close, at most one step
away. How many beacons does it need, where should they be, and what should the robot do when it senses them?

The usual order is to fix the sensors first, which gives a POMDP, and then look for a policy. Here both are searched for at the same time, similar to
[Chatterjee et al.](https://arxiv.org/abs/1710.00675) and [Konsta et al.](https://arxiv.org/abs/2405.10768), who choose what the agent can observe.

The start is an ordinary MDP: the robot in the room, without any sensors ([sketch.templ](../models/grid/sketch.templ)).

```{code-cell} python3
import itertools

import paynt
import z3

SIZE, RANGE = 5, 1
ACTIONS = ["up", "down", "right", "left"]

mdp = paynt.build_model("../models/grid/sketch.templ")
print(mdp.nr_states, "states,", mdp.nr_choices, "choices")
```

## The parameters and the coloring

The parameters are the positions of the beacons, and one action for every set of beacons that the robot may sense. With $K$ beacons, these are $2^K$ observation
classes.

The coloring says which parameter values enable which choice of the MDP. The choice *up* in a cell is enabled if the policy says *up* for the beacons that are
sensed from this cell. This is a formula over the parameters and the position of the state, and one formula per action is enough for the whole model:

```{code-cell} python3
def distance(a, b):
    return z3.If(a >= b, a - b, b - a)

def rule(sensed):
    """The name of the parameter with the action for a set of beacons."""
    return "sensing " + (" and ".join(map(str, sensed)) or "nothing")

def synthesize(num_beacons):
    beacons = range(num_beacons)
    space = paynt.ParameterSpace()
    for beacon in beacons:
        space.add_parameter(f"x{beacon}", list(range(SIZE)))
        space.add_parameter(f"y{beacon}", list(range(SIZE)))
    observations = [sensed for size in range(num_beacons + 1) for sensed in itertools.combinations(beacons, size)]
    for sensed in observations:
        space.add_parameter(rule(sensed), ACTIONS)

    builder = paynt.ColoringBuilder.for_model(mdp, space)
    x, y = builder.state_variable("x"), builder.state_variable("y")
    close = [distance(builder.parameter(f"x{b}"), x) + distance(builder.parameter(f"y{b}"), y) <= RANGE for b in beacons]
    for action in ACTIONS:
        cases = []
        for sensed in observations:
            seen = [close[b] if b in sensed else z3.Not(close[b]) for b in beacons]
            cases.append(z3.And(*seen, builder.option_is(rule(sensed), action)))
        builder.color(builder.choices(action), z3.Or(cases))

    problem = paynt.from_coloring(mdp, space, builder.build(), 'R{"steps"}min=? [F "home"]')
    return paynt.synthesize(problem, engine="smpmc", timeout=120)
```

## How many beacons?

```{code-cell} python3
for num_beacons in [1, 2, 3]:
    result = synthesize(num_beacons)
    answer = f"{result.value:.4f} steps" if result.success else "impossible"
    print(f"{num_beacons} beacons, {2**num_beacons} observation classes: {answer}{'' if result.stopped_by is None else ' (not proven)'}")
```

With one or two beacons, some starting positions never lead home, whatever the placement and whatever the policy. Three beacons are enough. Is this good? A robot
that knows its exact position would need the average distance divided by 0.9, the probability that a move works:

```{code-cell} python3
print(sum(abs(x - 1) + abs(y - 1) for x in range(SIZE) for y in range(SIZE)) / SIZE**2 / 0.9)
```

So three well-placed beacons are as good as knowing the exact position. This is the room, with the beacons (triangles), the cells where they are
sensed, and the action in every cell:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

found = result.assignment.to_dict()

ARROWS = {"up": "↑", "down": "↓", "right": "→", "left": "←"}
COLORS = ["#257de0", "#f47230", "#00b894"]
beacons = [(found[f"x{b}"], found[f"y{b}"]) for b in range(num_beacons)]

figure, axes = plt.subplots(figsize=(4, 4))
for x, y in itertools.product(range(SIZE), repeat=2):
    sensed = [b for b, (bx, by) in enumerate(beacons) if abs(bx - x) + abs(by - y) <= RANGE]
    for b in sensed:
        axes.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color=COLORS[b], alpha=0.3, linewidth=0))
    axes.text(x, y, "home" if (x, y) == (1, 1) else ARROWS[found[rule(sensed)]], ha="center", va="center", fontsize=11 if (x, y) == (1, 1) else 18)
for b, (x, y) in enumerate(beacons):
    axes.plot(x - 0.33, y + 0.33, marker="^", markersize=11, color=COLORS[b])
axes.set(xlim=(-0.5, SIZE - 0.5), ylim=(-0.5, SIZE - 0.5), xticks=range(SIZE), yticks=range(SIZE), xlabel="x", ylabel="y")
axes.set_xticks([x + 0.5 for x in range(SIZE)], minor=True)
axes.set_yticks([y + 0.5 for y in range(SIZE)], minor=True)
axes.grid(which="minor", color="#d0d0d0")
axes.tick_params(which="both", length=0)
plt.show()
```

## Why a general coloring?

In PAYNT's standard coloring, a choice belongs to one value of each parameter it depends on. The sensed beacons depend on all the positions at once, so every
choice would have to be copied for every placement of all the beacons. The general coloring keeps the MDP as it is.

| Beacons | Observation classes | Choices with copies | Choices here |
|---|---|---|---|
| 1 | 2 | 2 407 | 103 |
| 2 | 4 | 60 007 | 103 |
| 3 | 8 | 1 500 007 | 103 |
| 4 | 16 | 37 500 007 | 103 |

General colorings work with the engines smpmc and cegis. The engines ar and hybrid need the standard one.
