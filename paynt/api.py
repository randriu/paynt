"""
api - "User-friendly" API for PAYNT.

This module exposes high-level functions for programmatic use of PAYNT.
"""

from __future__ import annotations

from typing import Any

from . import version

__all__ = ["get_version", "get_synthesizer", "default_engine"]


def get_version() -> str:
    """Return PAYNT version string."""
    return version()


def default_engine(feature_kind: str, policy_tree: bool = False) -> str:
    """The engine used when none is given: AR, except for robust synthesis over a family of MDPs, where AR's bounds let the environment cooperate and SMPMC
    decides the environment by a quantifier."""
    return "smpmc" if feature_kind == "family" and not policy_tree else "ar"


def get_synthesizer(
    colored_mdp_factory: Any,
    task: Any,
    method: str | None = None,
    fsc_synthesis: bool = False,
    storm_control: Any = None,
    dtnest: bool = False,
    policy_tree: bool = False,
) -> Any:
    """Get the correct synthesizer for the given colored MDP and task.

    :param colored_mdp_factory: the factory that produces the ColoredMdp to synthesize
    :param task: the SynthesisTask this run is solving
    :param method: the engine that searches the colored MDPs ("onebyone"/"ar"/"cegis"/"hybrid"/"smpmc"), also inside a feature-specific driver; None for
        the default, see default_engine
    :param fsc_synthesis: for FSC-unfolding features (POMDP/POSMG/Dec-POMDP), enable incremental FSC
        synthesis over increasing memory sizes rather than plain synthesis over the current unfolding
    :param storm_control: for POMDP with fsc_synthesis, an optional StormPOMDPControl to run SAYNT instead
        of plain PAYNT POMDP synthesis
    :param dtnest: for decision trees, use the dtnest synthesizer, whose searches for subtrees use the engine
    :param policy_tree: for an MDP family, a policy for each environment, organized in a policy tree, instead of one policy for every environment
    :return: a synthesizer ready to .run()/.synthesize()/.evaluate()
    """
    import paynt.specification.property
    import paynt.synthesizer.synthesizer
    import paynt.utils.error_handling

    feature_kind = colored_mdp_factory.feature_kind
    if method is None:
        method = default_engine(feature_kind, policy_tree)
    if fsc_synthesis:
        paynt.utils.error_handling.require_sketch_kind("--fsc-synthesis", feature_kind, ("pomdp", "decpomdp", "posmg"))
    if storm_control is not None:
        paynt.utils.error_handling.require_sketch_kind("--storm-pomdp", feature_kind, ("pomdp",))
        if not fsc_synthesis:
            raise paynt.utils.error_handling.InvalidInputError("--storm-pomdp runs SAYNT, which synthesizes FSCs: it needs --fsc-synthesis")
        paynt.utils.error_handling.require_method_ar(method, "SAYNT (--storm-pomdp)", "it is built on AR")
    if dtnest:
        paynt.utils.error_handling.require_sketch_kind("--dtnest", feature_kind, ("dt",))
    if policy_tree:
        paynt.utils.error_handling.require_sketch_kind("--policy-tree", feature_kind, ("family",))
        paynt.utils.error_handling.require_method_ar(method, "the policy tree (--policy-tree)", "it is built on AR")
    paynt.utils.error_handling.require_sketch_kind_for_conditional(task.specification, feature_kind)
    sound = paynt.specification.property.Property.sound
    paynt.utils.error_handling.require_sound_specification(task.specification, sound, paynt.specification.property.Property.certify)

    if feature_kind == "pomdp_family":
        # a family-of-POMDPs sketch isn't run through a Synthesizer at all (see e.g.
        # paynt.mdp_family.pomdp._utils.build_dtmc_sketch instead)
        import logging

        logging.getLogger(__name__).info("nothing to do with the POMDP sketch, aborting...")
        exit(0)

    if feature_kind == "dt":
        from paynt.dt import DtSynthesizer
        from paynt.dt.dtnest import DtNest

        if dtnest:
            paynt.utils.error_handling.require_unsound_mode(sound, "--dtnest", "it compares the values of trees without their bounds")
            return DtNest(colored_mdp_factory, task, method=method)
        return DtSynthesizer(colored_mdp_factory, task, method=method)

    if feature_kind == "pomdp" and fsc_synthesis:
        import paynt.pomdp

        # its FSCs are those of the POMDP, not of the product with the phases
        paynt.utils.error_handling.require_shared_conditional_parameters(task, "--fsc-synthesis")
        if storm_control is not None:
            paynt.utils.error_handling.require_no_conditional(task.specification, "SAYNT (--storm-pomdp)", "use --fsc-synthesis without --storm-pomdp")
            paynt.utils.error_handling.require_unsound_mode(sound, "SAYNT (--storm-pomdp)", "Storm's belief exploration gives no bounds that PAYNT reads")
            return paynt.pomdp.saynt.SayntSynthesizer(colored_mdp_factory, task, method, storm_control)
        return paynt.pomdp.PomdpSynthesizer(colored_mdp_factory, task, method)

    if feature_kind == "decpomdp" and fsc_synthesis:
        import paynt.pomdp

        return paynt.pomdp.decpomdp.DecPomdpSynthesizer(colored_mdp_factory, task, method)

    if feature_kind == "family":
        import paynt.mdp_family
        import paynt.mdp_family.robust

        if policy_tree:
            return paynt.mdp_family.PolicyTreeSynthesizer(colored_mdp_factory.build(), task)
        # one policy for every environment
        colored_mdp = paynt.mdp_family.robust.robust_colored_mdp(colored_mdp_factory.build())
        return paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method)

    if feature_kind == "posmg" and fsc_synthesis:
        import paynt.pomdp

        return paynt.pomdp.posmg.PosmgSynthesizer(colored_mdp_factory, task, method)

    colored_mdp = colored_mdp_factory.build()
    if task.conditional_parameters == "per-phase":
        import paynt.utils.conditional

        colored_mdp = paynt.utils.conditional.unfold_phases(colored_mdp, task.specification)
    return paynt.synthesizer.synthesizer.Synthesizer.for_method(colored_mdp, task, method)
