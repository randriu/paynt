"""ExistsForallConstraint: robust synthesis (arXiv:2511.08078, Section 4.4) -- exists a choice of the non-quantified parameters such that viable(...) holds for
every in-range choice of ctx.forall_parameters.

Z3 decides this via MBQI; the theory solver needs nothing quantifier-specific.
"""

from __future__ import annotations

from typing import Any

import z3

# direct name import, see exists.py
from paynt.parameter_space.constraints.constraint import Constraint, ConstraintContext

import paynt.utils.error_handling


class ExistsForallConstraint(Constraint):
    name = "exists_forall"

    def build(self, ctx: ConstraintContext) -> list[Any]:
        viable = ctx.requires_viable()
        if not ctx.forall_parameters:
            raise paynt.utils.error_handling.InvalidInputError("exists_forall needs at least one universally quantified parameter")
        forall_variables = [ctx.variables[parameter] for parameter in ctx.forall_parameters]
        in_range = ctx.in_range()
        clauses = [in_range, z3.ForAll(forall_variables, z3.Implies(in_range, viable(*ctx.variables)))]
        # MBQI only instantiates quantifiers with values occurring in ground terms of the formula, so put every value the variables can take in scope
        for value in range(2**ctx.width):
            clauses.append(z3.BitVec(f"__forall_value_{value}", ctx.width, ctx=ctx.z3_context) == ctx.value(value))
        return clauses
