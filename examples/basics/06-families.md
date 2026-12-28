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

The holes of an MDP sketch describe the environment, for example where the rocks are, and every combination of values is an MDP of its own. There are two questions to
ask about such a family. The model here ([sketch.templ](../../models/tests/mdp-family-rocks-4-2/sketch.templ)) has two rocks on a 4x4 grid, 81 environments in all.

**Is there one policy that works in every environment?** This is the robust policy, and the default.

```{code-cell} python3
import paynt

problem = paynt.load("../../models/tests/mdp-family-rocks-4-2")
result = paynt.synthesize(problem, timeout=60)
print("one policy for all environments:", result.success)
for rule in result.to_json()["policy"][:5]:
    print(rule["state"], "->", rule["action"])
```

**Which policy works in which environment?** The policy tree splits the environments until one policy works for each part. A leaf without a policy proves that there is
none for its environments.

```{code-cell} python3
result = paynt.synthesize(problem, policy_tree=True, timeout=60)
print(result.policy_tree.size_line())
```

The [drone example](../use-cases/drone.md) shows how to read such a tree.

## On the command line

    paynt models/tests/mdp-family-rocks-4-2 --export-synthesis policy
    paynt models/tests/mdp-family-rocks-4-2 --policy-tree --export-synthesis tree
