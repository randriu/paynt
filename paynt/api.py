"""
api - "User-friendly" API for PAYNT.

This module exposes high-level functions for programmatic use of PAYNT, also as paynt.load, paynt.synthesize, ...: see examples/ for how to use them.

    problem = paynt.load("examples/models/maze", tree_depth=2)  # or paynt.from_model, paynt.from_coloring
    result = paynt.synthesize(problem, timeout=60)
    result.export("maze")

It is a thin layer for the common tasks. To go deeper, use the modules of PAYNT as a library: Problem.factory makes the colored MDPs (paynt.colored_mdp),
Problem.task has the specification and the settings (paynt.task), and get_synthesizer gives the synthesizer of the two (paynt.synthesizer), before it is run.
"""

from __future__ import annotations

import contextlib
import inspect
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import version

if TYPE_CHECKING:
    import graphviz

    import paynt.parameter_space.parameter_space
    import paynt.result
    import paynt.task

__all__ = ["Problem", "build_model", "from_coloring", "from_model", "get_synthesizer", "get_version", "load", "synthesize"]


def get_version() -> str:
    """Return PAYNT version string."""
    return version()


@dataclass
class Problem:
    """What to synthesize, made by load, from_model or from_coloring; it can be solved several times.

    Its specification is fixed, as the model is prepared for it: for another one, make another problem.
    """

    # makes the colored MDPs, see get_synthesizer
    factory: Any = field(repr=False)
    # the specification and the settings of the search
    task: paynt.task.SynthesisTask = field(repr=False)
    # what the model is: "generic" (every value of the parameters gives a Markov chain), "dt", "dt_pomdp", "family", "pomdp", "decpomdp" or "posmg"
    kind: str = field(init=False)
    specification: str = field(init=False)
    # how its models are checked, which is global: loading another problem changes it
    _checking: dict[str, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        import paynt.specification.property
        import paynt.utils.error_handling

        self.kind = paynt.utils.error_handling.sketch_kind(self.factory)
        self.specification = str(self.task.specification)
        self._checking = paynt.specification.property.Property.settings()

    def to_graphviz(self, assignment: paynt.parameter_space.parameter_space.ParameterSpace | None = None, others: bool = True) -> graphviz.Digraph:
        """A picture of the model, if it is small: an MDP with the color of each choice below its action, or a POMDP, whose states of the same fill look the
        same to the agent.

        :param assignment: values of the parameters, whose choices are highlighted, for example Result.assignment; not for a tree or an FSC, see
            Result.to_graphviz
        :param others: whether to draw the choices that the assignment does not enable
        """
        import paynt.utils.picture

        return paynt.utils.picture.problem_picture(self, assignment, others)


#: the options of a problem that the model checking reads, the others are fields of its task (see _problem)
_CHECKING_OPTIONS = ("relative_error", "precision", "sound", "certify", "conditional_algorithm", "dtmc_precision")


def _problem(load: Any, options: dict[str, Any]) -> Problem:
    """The problem of a factory and a task that load makes for the options, which are checked: neither SynthesisTask nor load complains about an unknown one."""
    import paynt.task
    import paynt.utils.error_handling

    checking = {name: value for name, value in options.items() if name in _CHECKING_OPTIONS}
    task_options = {name: value for name, value in options.items() if name not in _CHECKING_OPTIONS}
    problem = Problem(*load(task_kwargs=task_options, **checking))
    known = set(inspect.signature(paynt.task.SynthesisTask).parameters) - {"properties", "timeout", "use_exact", "export_synthesis_filename_base"}
    known |= set(getattr(getattr(problem.factory, "build_task", None), "__dataclass_fields__", {}))
    paynt.utils.error_handling.require_known_options(list(task_options), sorted(known | set(_CHECKING_OPTIONS)), problem.kind)
    return problem


def load(path: str, properties: str | None = None, props: str | None = None, exact: bool = False, **options: Any) -> Problem:
    """Load a problem from files.

    :param path: a sketch or a model without holes (PRISM, JANI, DRN, UMB or Cassandra), or its folder, if it is called sketch.templ or is the only model there
    :param properties: the properties as text, separated by ";" or new lines, instead of the file props
    :param props: the properties file in the folder of the model; by default sketch.props, or the one named like the model, or the only one
    :param exact: check the models in exact arithmetic
    :param options: settings of the problem, by the names of the fields of its task, for example tree_depth and fsc_with_trees (paynt.dt.task.DtTask),
        memory_size (paynt.pomdp.task.PomdpTask) or forall_pattern (paynt.task.SynthesisTask); and of the model checking, for example sound and precision (see
        paynt.parser.sketch.Sketch.load_sketch)
    """
    import paynt.parser.project
    import paynt.parser.sketch

    sketch_path, properties_path = paynt.parser.project.find_files(path, props=props)

    def load_sketch(**settings: Any) -> Any:
        return paynt.parser.sketch.Sketch.load_sketch(sketch_path, properties_path, use_exact=exact, properties=properties, **settings)

    return _problem(load_sketch, options)


def from_model(model: Any, properties: str, **options: Any) -> Problem:
    """The problem of a sparse MDP or POMDP of stormpy: a decision tree for an MDP, or for a POMDP given a tree_depth, else a finite-state controller.

    :param properties: the properties as text, about the labels and the rewards of the model
    :param options: see load; the model checking is exact if the model is
    """
    import paynt.parser.sketch

    def load_model(**settings: Any) -> Any:
        return paynt.parser.sketch.Sketch.load_model(model, properties, **settings)

    return _problem(load_model, options)


def from_coloring(mdp: Any, parameter_space: paynt.parameter_space.parameter_space.ParameterSpace, coloring: Any, properties: str, **options: Any) -> Problem:
    """The problem of a colored MDP: which values of the parameters meet the specification, if a choice is enabled for the values of its color only.

    :param mdp: a sparse MDP of stormpy
    :param coloring: the coloring of its choices, made by paynt.ColoringBuilder
    :param properties: see from_model
    :param options: see load
    """
    import paynt.parser.sketch

    def load_model(**settings: Any) -> Any:
        return paynt.parser.sketch.Sketch.load_model(mdp, properties, parameter_space, coloring, **settings)

    return _problem(load_model, options)


def build_model(path: str, exact: bool = False) -> Any:
    """The sparse model of a PRISM program without holes, with everything that PAYNT reads: the valuations of its states and observations, the names of its
    actions, and all its labels and rewards."""
    import paynt.model.model_builder
    import paynt.parser.prism_parser

    program, _holes = paynt.parser.prism_parser.PrismParser.load_sketch_prism(path)
    return paynt.model.model_builder.ModelBuilder.from_prism(program, use_exact=exact)


def synthesize(
    problem: Problem,
    engine: str = "ar",
    timeout: float | None = None,
    optimum_threshold: float | None = None,
    fsc_synthesis: bool = False,
    dtnest: bool = False,
    policy_tree: bool = False,
) -> paynt.result.Result:
    """Solve a problem.

    When the time is up, or on an interrupt (Ctrl+C), the result is the best solution found so far (see Result.stopped_by).

    :param engine: the search engine, "ar", "cegis", "hybrid" or "smpmc"; or "onebyone", which only enumerates the designs
    :param timeout: the time limit in seconds
    :param optimum_threshold: a value of the objective that the solution has to improve on
    :param fsc_synthesis: for a POMDP, controllers of growing memory, until the time limit
    :param dtnest: for an MDP, a tree made from the optimal policy and then reduced, by dtNest
    :param policy_tree: for a family of MDPs, a policy tree instead of one policy for all environments
    """
    import paynt.specification.property
    import paynt.utils.error_handling
    import paynt.utils.timer

    if problem.kind == "pomdp_family":
        raise paynt.utils.error_handling.UnsupportedError("synthesis for a family of POMDPs is not supported")
    paynt.specification.property.Property.use_settings(problem._checking)
    # only the main thread can handle an interrupt
    catches_interrupts = threading.current_thread() is threading.main_thread()
    interrupts = paynt.utils.timer.Interrupt.catching() if catches_interrupts else contextlib.nullcontext()
    with paynt.utils.timer.GlobalTimer.limiting(timeout), interrupts:
        synthesizer = get_synthesizer(problem.factory, problem.task, engine, fsc_synthesis, dtnest=dtnest, policy_tree=policy_tree)
        result: paynt.result.Result = synthesizer.run(optimum_threshold)
    return result


def get_synthesizer(
    colored_mdp_factory: Any,
    task: Any,
    method: str = "ar",
    fsc_synthesis: bool = False,
    storm_control: Any = None,
    dtnest: bool = False,
    policy_tree: bool = False,
) -> Any:
    """Get the correct synthesizer for the given colored MDP and task.

    :param colored_mdp_factory: the factory that produces the ColoredMdp to synthesize
    :param task: the SynthesisTask this run is solving
    :param method: the engine that searches the colored MDPs ("onebyone"/"ar"/"cegis"/"hybrid"/"smpmc"), also inside a feature-specific driver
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
    sketch_kind = paynt.utils.error_handling.sketch_kind(colored_mdp_factory)
    if fsc_synthesis:
        paynt.utils.error_handling.require_sketch_kind("--fsc-synthesis", sketch_kind, ("pomdp", "decpomdp", "posmg"))
    if storm_control is not None:
        paynt.utils.error_handling.require_sketch_kind("--storm-pomdp", sketch_kind, ("pomdp",))
        if not fsc_synthesis:
            raise paynt.utils.error_handling.InvalidInputError("--storm-pomdp runs SAYNT, which synthesizes FSCs: it needs --fsc-synthesis")
        paynt.utils.error_handling.require_method_ar(method, "SAYNT (--storm-pomdp)", "it is built on AR")
    if dtnest:
        paynt.utils.error_handling.require_sketch_kind("--dtnest", feature_kind, ("dt",))
    if policy_tree:
        paynt.utils.error_handling.require_sketch_kind("--policy-tree", feature_kind, ("family",))
        paynt.utils.error_handling.require_method_ar(method, "the policy tree (--policy-tree)", "it is built on AR")
        paynt.utils.error_handling.require_search_settings_read(task.ar_settings, (), "the policy tree (--policy-tree)")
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
