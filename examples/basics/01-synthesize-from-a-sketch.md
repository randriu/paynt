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

# Synthesize from a sketch

A sketch is a probabilistic program with holes, and a specification. PAYNT looks for values of the holes such that the program meets the specification. The sketch
here ([sketch.templ](../models/sender/sketch.templ)) is a sender that repeats a message over a lossy link until it gets through. Three holes are open: the power of the
first attempt, the power of the retries, and the time to wait before a retry.

## Any solution

The folder also has the specification, `sketch.props`, which asks for an expected cost of at most 4.7:

```{code-cell} python3
import paynt

SENDER = "../models/sender"

problem = paynt.load(SENDER)
result = paynt.synthesize(problem, timeout=60)
print(result.success, result.assignment.to_dict())
```

## The best solution

With an objective in the specification, PAYNT looks for the best values. When the search finishes, they are proven to be the best. To change the specification, load
the sketch again with other properties, which may be given as text:

```{code-cell} python3
problem = paynt.load(SENDER, 'R{"cost"}min=? [F "delivered"]')
best = paynt.synthesize(problem)
print(best.value, best.assignment.to_dict())
print("the optimum is between", best.optimum_bounds.lower, "and", best.optimum_bounds.upper)
```

This is the sender with these values, a Markov chain. Below every action are the holes that it depends on:

```{code-cell} python3
problem.to_graphviz(best.assignment, others=False)
```

## No solution

If nothing meets the specification, PAYNT proves that. If the time limit stops the search first, `stopped_by` says so, and the answer is unknown.

```{code-cell} python3
result = paynt.synthesize(paynt.load(SENDER, 'R{"cost"}<=4.5 [F "delivered"]'))
print(result.success, result.stopped_by)
```

## Save the result

`best.export("sender")` writes the best solution to `sender.json`, with a picture if it is a controller or a tree. `to_json` gives the same data in Python:

```{code-cell} python3
import json

print(json.dumps(best.to_json(), indent=2))
```

## On the command line

    paynt examples/models/sender --props optimal.props --export-synthesis sender
