from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

from . import version

import paynt.api
import paynt.utils.timer
import paynt.utils.version_check
import paynt.parser.project
import paynt.parser.sketch
import paynt.specification.property
import paynt.utils.conditional
import paynt.utils.error_handling

import paynt.pomdp
import paynt.dt._cli
import paynt.dt.dtnest._cli
import paynt.pomdp._cli
import paynt.pomdp.saynt._cli
import paynt.mdp_family._cli
import paynt.synthesizer._cli
import paynt.synthesizer.smpmc._cli

import rich_click as click
from click import get_current_context
from click.core import ParameterSource
import sys
import os
import cProfile
import pstats

import logging

logger = logging.getLogger(__name__)


def add_options(options: list[Any]) -> Any:
    """Standard click idiom for composing a decorator list built elsewhere (here, a feature's own _cli.py) onto a command function, applied in the same order as
    if the decorators had been written inline."""

    def _add_options(func: Any) -> Any:
        for option in reversed(options):
            func = option(func)
        return func

    return _add_options


def print_version(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    """Eager --version callback: prints the version and exits immediately, before click validates the otherwise-required PROJECT argument."""
    if not value or ctx.resilient_parsing:
        return
    click.echo(f"Paynt {version()}")
    ctx.exit()


def setup_logger(log_path: str | None = None) -> list[logging.Handler]:
    """Setup routine for logging."""
    root = logging.getLogger()
    # root.setLevel(logging.DEBUG)
    root.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(filename)s:%(lineno)d - %(message)s")

    handlers: list[logging.Handler] = []
    if log_path is not None:
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        handlers.append(fh)
    sh = logging.StreamHandler(sys.stdout)
    handlers.append(sh)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    for h in handlers:
        root.addHandler(h)
    return handlers


@click.command()
@click.argument("project", type=click.Path(exists=True))
@click.option(
    "--sketch",
    show_default="sketch.templ, or else the only model",
    panel="Model & specification loading",
    help="name of the sketch file in the project, or of a model without holes",
)
@click.option(
    "--props",
    show_default="sketch.props, or else the one named like the model, or else the only one",
    panel="Model & specification loading",
    help="name of the properties file in the project",
)
@click.option("--prop", panel="Model & specification loading", help="the properties themselves, instead of a properties file; several separated by ';'")
@click.option(
    "--constraint-bound",
    type=click.FLOAT,
    panel="Model & specification loading",
    help="bound for creating constrained POMDP for Cassandra models",
)
@click.option("--relative-error", type=click.FLOAT, default="0", show_default=True, panel="Synthesis", help="relative error for optimal synthesis")
@click.option("--optimum-threshold", type=click.FLOAT, panel="Synthesis", help="known optimum bound")
@click.option("--precision", type=click.FLOAT, default=1e-4, panel="Synthesis", help="model checking precision for MDPs")
@click.option("--dtmc-precision", type=click.FLOAT, default=1e-6, panel="Synthesis", help="model checking precision for Markov chains")
@click.option(
    "--exact",
    is_flag=True,
    default=False,
    panel="Synthesis",
    help="use exact arithmetic, with --engine ar, onebyone or smpmc (not for decision trees or MDP families with the policy tree)",
)
@click.option(
    "--sound",
    is_flag=True,
    default=False,
    panel="Synthesis",
    help="decide only by verdicts that Storm's bounds certify (up to floating-point rounding); designs they leave open are reported as undecided",
)
@click.option(
    "--certify",
    is_flag=True,
    default=False,
    panel="Synthesis",
    help="like --sound, but every bound comes from a Storm certificate that is checked against the model; reachability properties only",
)
@click.option(
    "--conditional-algorithm",
    type=click.Choice(list(paynt.specification.property.CONDITIONAL_ALGORITHMS)),
    default="default",
    show_default=True,
    panel="Synthesis",
    help="Storm's algorithm for conditional properties P[F target || F condition]",
)
@click.option(
    "--conditional-parameters",
    type=click.Choice(paynt.utils.conditional.CONDITIONAL_PARAMETERS),
    default="shared",
    show_default=True,
    panel="Synthesis",
    help="for a conditional property: one parameter assignment for the whole run, or a copy of the parameters for after the condition and after the target "
    "is reached (each phase may choose them anew)",
)
@click.option("--timeout", type=int, panel="Synthesis", help="timeout (s)")
@click.option(
    "--engine",
    "--method",
    "engine",
    type=click.Choice(["onebyone", "ar", "cegis", "hybrid", "smpmc"]),
    default="ar",
    show_default=True,
    panel="Synthesis",
    help="the engine that searches the colored MDPs, also inside FSC, decision-tree and robust synthesis (--method is its old name)",
)
@click.option("--disable-expected-visits", is_flag=True, default=False, panel="Synthesis", help="do not compute expected visits for the splitting heuristic")
@click.option(
    "--constraint",
    type=click.Choice(["exists", "costs", "prob0", "prob1"]),
    default=None,
    panel="Synthesis",
    help="custom constraint over the parameter space (engines onebyone, cegis and smpmc); defaults to a plain existential search",
)
@click.option(
    "--forall",
    type=str,
    default=None,
    panel="Synthesis",
    help="regex over parameter names selecting the universally quantified ones: a design fixes the others and must work for every value of these "
    "(robust synthesis); for an MDP sketch, they are its parameters (the environment) unless given",
)
@click.option(
    "--costs-threshold", type=int, default=None, panel="Synthesis", help="threshold for --constraint costs (reads a sketch.costs file in the project)"
)
@add_options(paynt.synthesizer._cli.options)
@click.option(
    "--fsc-synthesis",
    is_flag=True,
    default=False,
    panel="FSC synthesis (POMDP / Dec-POMDP / POSMG / family)",
    help="enable incremental synthesis of FSCs for a (Dec-)POMDP",
)
@click.option(
    "--fsc-memory-size",
    default=1,
    show_default=True,
    panel="FSC synthesis (POMDP / Dec-POMDP / POSMG / family)",
    help="implicit memory size for (Dec-)POMDP FSCs; with --tree-depth, the memory nodes of the tree of a POMDP",
)
@add_options(paynt.pomdp._cli.options)
@add_options(paynt.pomdp.saynt._cli.options)
@add_options(paynt.mdp_family._cli.options)
@add_options(paynt.dt._cli.options)
@add_options(paynt.dt.dtnest._cli.options)
@add_options(paynt.synthesizer.smpmc._cli.options)
@click.option("--export", type=click.Choice(["jani", "drn", "pomdp"]), panel="Output", help="export the model to specified format and abort")
@click.option(
    "--export-synthesis",
    type=click.Path(),
    default=None,
    panel="Output",
    help="write the result to PATH.json, and a picture of a controller or a tree to PATH.dot and PATH.png",
)
@click.option("--profiling", is_flag=True, default=False, panel="Output", help="run profiling")
@click.option(
    "--version", is_flag=True, default=False, is_eager=True, expose_value=False, callback=print_version, panel="Output", help="print PAYNT version and exit"
)
def paynt_run(
    project: str,
    sketch: str | None,
    props: str | None,
    prop: str | None,
    relative_error: float,
    optimum_threshold: float | None,
    precision: float,
    dtmc_precision: float,
    exact: bool,
    sound: bool,
    certify: bool,
    conditional_algorithm: str,
    conditional_parameters: str,
    timeout: int | None,
    export: str | None,
    engine: str,
    disable_expected_visits: bool,
    fsc_synthesis: bool,
    fsc_memory_size: int,
    posterior_aware: bool,
    storm_pomdp: bool,
    iterative_storm: tuple[int, int, int] | None,
    get_storm_result: int | None,
    storm_options: str,
    prune_storm: bool,
    use_storm_cutoffs: bool,
    unfold_strategy_storm: str,
    export_synthesis: str | None,
    mdp_discard_unreachable_choices: bool,
    policy_tree: bool,
    tree_depth: int | None,
    tree_enumeration: bool,
    fsc_with_trees: bool,
    tree_map_scheduler: str | None,
    add_dont_care_action: bool,
    constraint_bound: float | None,
    dtnest: bool,
    dtnest_subtree_depth: int,
    dtnest_error_threshold: float,
    constraint: str | None,
    costs_threshold: int | None,
    forall: str | None,
    ar_search: str,
    ar_binary_split: bool,
    ar_learned_splitter: bool,
    ar_harmonization: bool,
    ar_harmonization_backoff: int,
    ar_order_children: bool,
    ar_lazy_pruning: bool,
    smpmc_verify_robust: bool,
    profiling: bool,
) -> None:

    if prop is not None and props is not None:
        raise click.UsageError("--prop and --props both give the properties, use one of them")
    if fsc_with_trees and tree_depth is None:
        raise click.UsageError("--fsc-with-trees needs --tree-depth, the depth of the tree of each memory node")

    profiler = None
    if profiling:
        profiler = cProfile.Profile()
        profiler.enable()
    paynt.utils.timer.GlobalTimer.start(timeout)

    logger.info(f"This is Paynt version {version()}.")
    paynt.utils.version_check.check_stormpy_compatibility()

    # Every option below that affects synthesis behavior (as opposed to model loading/parsing) is threaded
    # through as a SynthesisTask/feature-task field. Sketch.load_sketch doesn't know the sketch's feature
    # until it has parsed it, so task_kwargs carries every feature's options at once; both the generic
    # SynthesisTask and whichever feature-specific task ends up being constructed pick out only the keys
    # they recognize (see paynt.task.SynthesisTask.from_specification and e.g. paynt.dt.task.DtTask).
    task_kwargs: dict[str, Any] = {
        # SAYNT, whose run has no Result, writes its FSC itself
        "export_synthesis_filename_base": export_synthesis if storm_pomdp else None,
        "disable_expected_visits": disable_expected_visits,
        "memory_size": fsc_memory_size,
        "posterior_aware": posterior_aware,
        "discard_unreachable_choices": mdp_discard_unreachable_choices,
        "tree_enumeration": tree_enumeration,
        "fsc_with_trees": fsc_with_trees,
        "scheduler_path": tree_map_scheduler,
        "add_dont_care_action": add_dont_care_action,
        "max_subtree_depth": dtnest_subtree_depth,
        "error_threshold": dtnest_error_threshold,
        "constraint_name": constraint,
        "costs_threshold": costs_threshold,
        "costs_file_path": os.path.join(project if os.path.isdir(project) else os.path.dirname(project), "sketch.costs"),
        "forall_pattern": forall,
        "verify_robust": smpmc_verify_robust,
        "conditional_parameters": conditional_parameters,
        "ar_settings": ar_settings_given(
            search=ar_search,
            binary_split=ar_binary_split,
            learned_splitter=ar_learned_splitter,
            harmonization=ar_harmonization,
            harmonization_backoff=ar_harmonization_backoff,
            order_children=ar_order_children,
            lazy_pruning=ar_lazy_pruning,
        ),
    }

    # only a given tree depth sends a POMDP to decision-tree synthesis
    if tree_depth is not None:
        task_kwargs["tree_depth"] = tree_depth

    storm_control = None
    if storm_pomdp:
        storm_control = paynt.pomdp.saynt.StormPOMDPControl()
        storm_control.set_options(storm_options, get_storm_result, iterative_storm, use_storm_cutoffs, unfold_strategy_storm, prune_storm)

    with errors_of_the_input():
        sketch_path, properties_path = paynt.parser.project.find_files(project, sketch, props)
        colored_mdp_factory, task = paynt.parser.sketch.Sketch.load_sketch(
            sketch_path,
            properties_path,
            export,
            relative_error,
            precision,
            constraint_bound,
            exact,
            task_kwargs=task_kwargs,
            sound=sound,
            certify=certify,
            conditional_algorithm=conditional_algorithm,
            dtmc_precision=dtmc_precision,
            properties=prop,
        )
        require_options_for_the_sketch(paynt.utils.error_handling.sketch_kind(colored_mdp_factory))
        synthesizer = paynt.api.get_synthesizer(colored_mdp_factory, task, engine, fsc_synthesis, storm_control, dtnest, policy_tree)
        # SAYNT does not stop at a first SIGINT, so it gets the usual one, which aborts at once
        with paynt.utils.timer.Interrupt.catching() if storm_control is None else contextlib.nullcontext():
            result = synthesizer.run(optimum_threshold)
            interrupted = paynt.utils.timer.Interrupt.requested
        if export_synthesis is not None and not storm_pomdp:
            result.export(export_synthesis)

    if profiling:
        assert profiler is not None
        profiler.disable()
        print_profiler_stats(profiler)
    if interrupted:
        # the exit status of a program stopped by SIGINT, which tells a script that the search did not finish
        sys.exit(130)


#: the options that apply to some kinds of sketch only (see paynt.utils.error_handling.sketch_kind)
OPTIONS_FOR_SKETCH_KINDS = {
    "forall": ("generic", "family"),
    "fsc_memory_size": ("pomdp", "decpomdp", "posmg", "dt_pomdp"),
    "posterior_aware": ("pomdp",),
    "mdp_discard_unreachable_choices": ("family",),
    "tree_depth": ("dt", "dt_pomdp"),
    "tree_enumeration": ("dt", "dt_pomdp"),
    "tree_map_scheduler": ("dt", "dt_pomdp"),
    "add_dont_care_action": ("dt", "dt_pomdp"),
}

#: the options that apply only together with another one, or with one of its values
OPTIONS_FOR_OPTIONS: dict[str, tuple[str, Any]] = {
    "storm_options": ("storm_pomdp", None),
    "iterative_storm": ("storm_pomdp", None),
    "get_storm_result": ("storm_pomdp", None),
    "prune_storm": ("storm_pomdp", None),
    "use_storm_cutoffs": ("storm_pomdp", None),
    "unfold_strategy_storm": ("storm_pomdp", None),
    "mdp_discard_unreachable_choices": ("policy_tree", None),
    "dtnest_subtree_depth": ("dtnest", None),
    "dtnest_error_threshold": ("dtnest", None),
    "costs_threshold": ("constraint", "costs"),
}


def require_options_for_the_sketch(sketch_kind: str) -> None:
    """Stop at an option that was given but does not apply: to a sketch of this kind, or without the option it belongs to."""
    context = get_current_context()
    names = {param.name: param.opts[0] for param in context.command.params if param.name is not None}
    given = {name for name in names if context.get_parameter_source(name) is not ParameterSource.DEFAULT}
    for name, kinds in OPTIONS_FOR_SKETCH_KINDS.items():
        if name in given:
            paynt.utils.error_handling.require_sketch_kind(names[name], sketch_kind, kinds)
    for name, (needed, value) in OPTIONS_FOR_OPTIONS.items():
        if name not in given:
            continue
        if needed not in given or (value is not None and context.params[needed] != value):
            together = names[needed] if value is None else f"{names[needed]} {value}"
            raise paynt.utils.error_handling.InvalidInputError(f"{names[name]} applies only together with {together}")


def ar_settings_given(**settings: Any) -> dict[str, Any]:
    """The AR search settings given on the command line (see paynt.synthesizer._cli): the others keep the defaults of SynthesizerAR."""
    context = get_current_context()
    return {name: value for name, value in settings.items() if context.get_parameter_source(f"ar_{name}") is not ParameterSource.DEFAULT}


@contextlib.contextmanager
def errors_of_the_input() -> Generator[None]:
    """Show an error in what PAYNT is asked to do as click shows a wrong option: its message, without a traceback."""
    try:
        yield
    except paynt.utils.error_handling.PayntError as error:
        raise click.ClickException(str(error)) from error


def print_profiler_stats(profiler: cProfile.Profile) -> None:
    stats = pstats.Stats(profiler)
    NUM_LINES = 10

    logger.debug("cProfiler info:")
    stats.sort_stats("tottime").print_stats(NUM_LINES)

    logger.debug("percentage breakdown:")
    # .stats/.total_tt are genuine pstats.Stats attributes at runtime, just missing from typeshed's stub
    entries = [(key, data[2]) for key, data in stats.stats.items()]  # type: ignore[attr-defined]
    entries = sorted(entries, key=lambda x: x[1], reverse=True)
    entries = entries[:NUM_LINES]
    for key, data in entries:
        module, line, method = key
        if module == "~":
            callee = method
        else:
            callee = f"{module}:{line}({method})"
        percentage = round(data / stats.total_tt * 100, 1)  # type: ignore[attr-defined]
        percentage_str = str(percentage).ljust(4)
        print(f"{percentage_str} %  {callee}")


def main() -> None:
    setup_logger()
    paynt_run()


if __name__ == "__main__":
    main()
