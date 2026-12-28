from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graphviz

import paynt.result

from . import _utils
from .decision_tree import DecisionTree


@dataclass
class DtResult(paynt.result.Result):
    tree: DecisionTree | None = None
    # for an FSC whose memory nodes have a tree each (--fsc-with-trees): the tree of each node, which are parts of tree
    node_trees: list[DecisionTree] | None = None

    def solution_to_json(self) -> dict[str, Any]:
        if self.node_trees is not None:
            return {"fsc": {"nodes": len(self.node_trees), "trees": [tree.to_json() for tree in self.node_trees]}}
        return {} if self.tree is None else {"tree": self.tree.to_json()}

    def to_graphviz(self) -> graphviz.Digraph | None:
        if self.node_trees is not None:
            return _utils.memory_node_trees_to_graphviz(self.node_trees)
        return None if self.tree is None else self.tree.to_graphviz()

    def to_text(self) -> str | None:
        if self.node_trees is not None:
            return _utils.memory_node_trees_to_string(self.node_trees)
        return None if self.tree is None else self.tree.to_string()
