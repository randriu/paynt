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

# Families of MDPs

The holes of an MDP sketch describe the environment, and every combination of values is an MDP of its own. There are two questions to ask about such a family.

In the model here ([sketch.templ](../models/bridge/sketch.templ)), a walker wants to cross a river before dark. Only one of five bridges is open, and a closed one can
be recognized only by walking up to it. Every step takes time: with probability 0.05, darkness falls.

## One policy for all environments

Is there one policy that works in every environment? This is a robust policy. It does not know which bridge is open. Here it should get the walker
across with probability 0.5:

```{code-cell} python3
import paynt
from paynt.utils.export import valuation_text

BRIDGE = "../models/bridge"

result = paynt.synthesize(paynt.load(BRIDGE, 'P>=0.5 [F "across"]'))
print("one policy for all environments:", result.success)
for rule in result.to_json()["policy"]:
    print(f"{valuation_text(rule['state']):<26} {rule['action']}")
```

The walker tries the bridge in the middle, then all bridges to the left, turns round, and tries those on the right.

## A policy for each environment

If the walker has to get across with probability 0.9, there is no time for a search, and no policy works everywhere:

```{code-cell} python3
problem = paynt.load(BRIDGE, 'P>=0.9 [F "across"]')
print("one policy for all environments:", paynt.synthesize(problem).success)
```

Which policy works in which environment? The policy tree splits the environments until one policy works for each part. A leaf without a policy (∅) proves that there is
none for its environments. Here, the bridges at the ends are too far away.

```{code-cell} python3
result = paynt.synthesize(problem, policy_tree=True)
result.to_graphviz()
```

The [drone example](../use-cases/drone.md) shows a larger family.

## On the command line

    paynt examples/models/bridge --export-synthesis policy
    paynt examples/models/bridge --policy-tree --export-synthesis tree
