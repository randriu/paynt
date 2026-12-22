"""Search-time bookkeeping for AR/CEGIS/Hybrid/policy-tree synthesis."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import paynt.parameter_space.parameter_space
import paynt.parameter_space.smt
import paynt.specification.property_result
import paynt.model.model

import logging

logger = logging.getLogger(__name__)


@dataclass
class ParentInfo:
    """Snapshot of a parent SearchNode's state, handed to each child produced by splitting it."""

    selected_choices: Any = None
    constraint_indices: list[int] | None = None
    refinement_depth: int | None = None
    # set only by dt.synthesizer.SynthesizerARDt.split_undecided_space; None for every other caller and
    # for a multi-property DT specification
    analysis_result: paynt.specification.property_result.MdpSpecificationResult | None = None
    scheduler_choices: Any = None
    # the best value of the objective a design of the node may have: the parent's best case, else what the parent inherited (None if unknown)
    objective_bound: Any = None


class SearchNode:
    """The current state of exploring one parameter (sub)space: which parameter_space it covers, the MDP induced by building that parameter_space against a
    ColoredMdp, and the outcome of checking the specification against it."""

    def __init__(self, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, parent_info: ParentInfo | None = None):
        self.parameter_space = parameter_space
        # the space at the root of the search and the options this node restricts it to, from which unpark rebuilds the space: (the parent's restrictions,
        # parameter, options), shared with the parent so that a node costs the same at any depth
        self.root_space = parameter_space
        self.restrictions: tuple[Any, int, list[int]] | None = None
        self.parent_info = parent_info
        if parent_info is None:
            self.refinement_depth = 0
        else:
            assert parent_info.refinement_depth is not None
            self.refinement_depth = parent_info.refinement_depth + 1
        self.constraint_indices: list[int] | None = parent_info.constraint_indices if parent_info is not None else None

        # populated by ColoredMdp.build(self.parameter_space, ...) -- always a SubMdp in practice (every
        # ColoredMdp.build override constructs one via SubmodelBuilder.build_submdp/build_from_choice_mask),
        # never a bare Mdp
        self.selected_choices: Any = None
        self.mdp: paynt.model.model.SubMdp | None = None
        # populated by Synthesizer.check_specification / SynthesizerARDt.verify_parameter_space
        # always an MdpSpecificationResult in practice (every producer -- SynthesizerAR.check_specification,
        # SynthesizerARDt.build_unsat_result -- constructs that subclass, never the bare base), so typed as
        # such rather than the more generic SpecificationResult
        self.analysis_result: paynt.specification.property_result.MdpSpecificationResult | None = None
        # lazily populated by SearchNode.encode, CEGIS/Hybrid only
        self.encoding: paynt.parameter_space.smt.ParameterSpaceEncoding | None = None
        # AR's best-first search by estimate (see SynthesizerAR.estimate_children): the estimate of the value of the node's best design, signed so that higher
        # is better, and what its check tells about the parameter split last: (the parameter, the share of its weight the node lost, the parent's best case)
        self.estimate: float | None = None
        self.split_loss: tuple[int, float, float] | None = None
        # AR's eager evaluation: the children of a node checked and split, which wait with it until it is explored
        self.children: list[SearchNode] | None = None
        # AR's learned split parameter (see SynthesizerAR.learned_splitter): the parameter split last and the score it was chosen by
        self.split_prediction: tuple[int, float] | None = None

    def collect_parent_info(self) -> ParentInfo:
        """Snapshot this node's state for handoff to the children it is about to be split into."""
        pi = ParentInfo()
        pi.selected_choices = self.selected_choices
        pi.refinement_depth = self.refinement_depth
        assert self.analysis_result is not None
        cr = self.analysis_result.constraints_result
        pi.constraint_indices = cr.undecided_constraints if cr is not None else []
        pi.objective_bound = self.parent_info.objective_bound if self.parent_info is not None else None
        optimality_result = self.analysis_result.optimality_result
        if isinstance(optimality_result, paynt.specification.property_result.MdpOptimalityResult) and optimality_result.primary is not None:
            # a decision without a value (see SynthesizerAR.check_conditional_objective) has no best case
            best_case = optimality_result.primary.optimistic_value
            if best_case is not None:
                pi.objective_bound = best_case
        return pi

    @staticmethod
    def objective_bound(nodes: list[SearchNode], minimizing: bool) -> Any:
        """The best value of the objective a design of the nodes may have, None if unknown for one of them (see ParentInfo.objective_bound)."""
        bounds: list[Any] = []
        for node in nodes:
            if node.parent_info is None or node.parent_info.objective_bound is None:
                return None
            bounds.append(node.parent_info.objective_bound)
        if not bounds:
            return None
        return min(bounds) if minimizing else max(bounds)

    def split(self, splitter: int, suboptions: list[list[int]]) -> list[SearchNode]:
        """Split self.parameter_space into subspaces and wrap each as a fresh child node of the same concrete type as self (so DtSearchNode/PolicyTreeNode
        children are produced automatically), carrying this node's snapshotted state via ParentInfo."""
        parent_info = self.collect_parent_info()
        parameter_subspaces = self.parameter_space.split(splitter, suboptions)
        children = [type(self)(parameter_subspace, parent_info) for parameter_subspace in parameter_subspaces]
        for child, options in zip(children, suboptions, strict=True):
            child.root_space = self.root_space
            child.restrictions = (self.restrictions, splitter, options)
        return children

    def park(self) -> None:
        """Drop the parameter space while the node waits to be explored: it holds every parameter, and a best-first search keeps many nodes open."""
        del self.parameter_space

    def unpark(self) -> None:
        """Rebuild the parameter space that park dropped."""
        if not hasattr(self, "parameter_space"):
            space = self.root_space.copy()
            restricted = set()
            restrictions = self.restrictions
            while restrictions is not None:
                restrictions, parameter, options = restrictions
                # the last restriction of a parameter is the narrowest
                if parameter not in restricted:
                    restricted.add(parameter)
                    space.parameter_set_options(parameter, options)
            self.parameter_space = space

    def drop_hint(self) -> None:
        """Drop the choices the parent selected, a hint as large as the quotient (see ColoredMdp.build), and the node's own, which its children wait with."""
        if self.parent_info is not None:
            self.parent_info.selected_choices = None
        if self.children:
            # one snapshot for all of them (see split)
            assert self.children[0].parent_info is not None
            self.children[0].parent_info.selected_choices = None

    def encode(self, smt_solver: paynt.parameter_space.smt.SmtSolver) -> None:
        if self.encoding is None:
            self.encoding = paynt.parameter_space.smt.ParameterSpaceEncoding(smt_solver, self.parameter_space)


class DepthFirst:
    """The open nodes of a search, the last one pushed first."""

    def __init__(self) -> None:
        self.nodes: list[SearchNode] = []
        self.max_size = 0

    def push(self, nodes: list[SearchNode]) -> None:
        self.nodes.extend(nodes)
        self.max_size = max(self.max_size, len(self.nodes))

    def pop(self) -> SearchNode:
        return self.nodes.pop()

    def __len__(self) -> int:
        return len(self.nodes)

    def open_nodes(self) -> list[SearchNode]:
        return list(self.nodes)


class BestFirst:
    """The open nodes of a search, the most promising first, plunging into the children of the nodes split last while they are nearly as promising.

    :param promise: how promising a node is, higher is better (inf if unknown, so it is not put off)
    :param tolerance: given the best promise of an open node, how much less a child may promise to be explored before it (0: never plunge, inf: always)
    :param max_open: with this many open nodes, always plunge, which keeps the number from growing much further
    """

    def __init__(self, promise: Callable[[SearchNode], float], tolerance: Callable[[float], float], max_open: int = 100000) -> None:
        self.promise = promise
        self.tolerance = tolerance
        self.max_open = max_open
        # [-promise, -order of push, node]: the most promising first, the last pushed among equals; node is None once it is taken while plunging, so that the
        # heap does not keep it (and the model it is checked on) after it is explored
        self.heap: list[list[Any]] = []
        self.counter = itertools.count()
        # the entries of the children pushed last that are still open, explored last first while plunging
        self.dive: list[list[Any]] = []
        self.size = 0
        self.max_size = 0

    def push(self, nodes: list[SearchNode]) -> None:
        for entry in self.dive:
            # children of an earlier split may wait long
            entry[2].drop_hint()
        self.dive = []
        for node in nodes:
            entry = [-self.promise(node), -next(self.counter), node]
            node.park()
            heapq.heappush(self.heap, entry)
            self.dive.append(entry)
        self.size += len(nodes)
        self.max_size = max(self.max_size, self.size)

    def best(self) -> list[Any]:
        while self.heap[0][2] is None:
            heapq.heappop(self.heap)
        return self.heap[0]

    def pop(self) -> SearchNode:
        best = self.best()
        self.size -= 1
        if self.dive:
            entry = self.dive[-1]
            if entry is not best and (self.size >= self.max_open or -entry[0] >= -best[0] - self.tolerance(-best[0])):
                self.dive.pop()
                node = entry[2]
                entry[2] = None
                node.unpark()
                return node
        heapq.heappop(self.heap)
        self.dive = [entry for entry in self.dive if entry is not best]
        node = best[2]
        node.unpark()
        return node

    def __len__(self) -> int:
        return self.size

    def open_nodes(self) -> list[SearchNode]:
        return [entry[2] for entry in self.heap if entry[2] is not None]
