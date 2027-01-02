from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graphviz

import paynt.result
import paynt.utils.export

from .policy_tree import PolicyTree


@dataclass
class PolicyTreeResult(paynt.result.Result):
    """Value/assignment (inherited from Result) are always left None here: a policy tree is a set of region-specific policies covering the whole family, not a
    single answer the way a normal synthesizer result is -- see paynt.result.Result's own docstring for this convention.

    A future family-wide synthesizer (searching for one policy that works across every family member) would return a plain Result with a real value/assignment
    instead, once built. TODO
    """

    policy_tree: PolicyTree | None = None

    def solution_to_json(self) -> dict[str, Any]:
        if self.policy_tree is None or self.colored_mdp is None:
            return {}
        policies = self.policy_tree.extract_policies(self.colored_mdp)
        return {
            "policy_tree": self.policy_tree.to_json(),
            "policies": {name: paynt.utils.export.policy_rules(policy) for name, policy in policies.items()},
        }

    def to_graphviz(self) -> graphviz.Digraph | None:
        return None if self.policy_tree is None else self.policy_tree.to_graphviz()
