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

# Controllers for POMDPs

In a POMDP, the agent does not see the state, only an observation. Its policy is a finite-state controller (FSC): it has a few memory nodes, and for every node and
observation it chooses an action and the next node.

In this small game ([sketch.templ](../models/signal/sketch.templ)), a light flashes red or green. When it is off again, the agent has to name the color.

```{code-cell} python3
import paynt

SIGNAL = "../models/signal"

paynt.load(SIGNAL).to_graphviz()
```

States of the same fill look the same to the agent. When it has to answer, in the blue states, it does not see which color it was.

## A fixed number of memory nodes

```{code-cell} python3
for memory_size in [1, 2]:
    result = paynt.synthesize(paynt.load(SIGNAL, memory_size=memory_size))
    print(f"{memory_size} memory nodes: right with probability {result.value}")
```

Without memory, the agent can only guess. Two nodes are enough to remember the color:

```{code-cell} python3
for rule in result.fsc.rules():
    print(f"node {rule['node']}, see {rule['observation']}: {rule['action']}, go to node {rule['next_node']}")
```

`result.to_graphviz()` draws the controller as an automaton, and `result.export("signal")` saves it.

```{code-cell} python3
result.to_graphviz()
```

## Let PAYNT choose

With `fsc_synthesis`, PAYNT adds memory step by step, where it helps, until the time limit. It returns the best controller found.

```{code-cell} python3
result = paynt.synthesize(paynt.load(SIGNAL), fsc_synthesis=True, timeout=3)
print(f"right with probability {result.value}, with {result.fsc.num_nodes} memory nodes")
```

PAYNT can also search for controllers whose rules are small decision trees, see [the heart disease example](../use-cases/heart-disease.md).

## On the command line

    paynt examples/models/signal --fsc-memory-size 2 --export-synthesis signal
    paynt examples/models/signal --fsc-synthesis --timeout 3
