"""Search-time bookkeeping for AR/CEGIS/Hybrid/policy-tree synthesis."""

from __future__ import annotations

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
        return [type(self)(parameter_subspace, parent_info) for parameter_subspace in parameter_subspaces]

    def encode(self, smt_solver: paynt.parameter_space.smt.SmtSolver) -> None:
        if self.encoding is None:
            self.encoding = paynt.parameter_space.smt.ParameterSpaceEncoding(smt_solver, self.parameter_space)
