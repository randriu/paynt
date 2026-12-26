"""AR search CLI options (AR, and the AR part of Hybrid), composed into paynt.cli.paynt_run via add_options([...]).

Only the options given on the command line reach the synthesizer (see SynthesisTask.ar_settings), the others keep the defaults of SynthesizerAR. A search that
does not read one that was given refuses it (see SynthesizerAR.search_settings): decision-tree synthesis, which keeps its own search, refuses all of them.
"""

import rich_click as click

import paynt.synthesizer.synthesizer_ar

_PANEL = "AR search (AR, Hybrid)"
_AR = paynt.synthesizer.synthesizer_ar.SynthesizerAR

# the SynthesizerAR attribute each option sets is its name without the "ar_" prefix
options = [
    click.option(
        "--ar-search",
        type=click.Choice(["best-first", "dfs"]),
        default=_AR.search,
        show_default=True,
        panel=_PANEL,
        help="with an objective, explore the open nodes by their best case or depth first (AR only: a search without an objective is depth first)",
    ),
    click.option(
        "--ar-binary-split/--no-ar-binary-split",
        default=_AR.binary_split,
        show_default=True,
        panel=_PANEL,
        help="with an objective, split a node into two children (the option the scheduler uses most with the unused ones, and the other used options) "
        "rather than one per option the scheduler uses",
    ),
    click.option(
        "--ar-learned-splitter/--no-ar-learned-splitter",
        default=_AR.learned_splitter,
        show_default=True,
        panel=_PANEL,
        help="with an objective, prefer to split on the parameters whose splits lowered the best case most so far",
    ),
    click.option(
        "--ar-harmonization/--no-ar-harmonization",
        default=_AR.harmonization,
        show_default=True,
        panel=_PANEL,
        help="round the inconsistent scheduler of an undecided node into a design and check it",
    ),
    click.option(
        "--ar-harmonization-backoff",
        type=click.IntRange(min=0),
        default=_AR.harmonization_backoff,
        show_default=True,
        panel=_PANEL,
        help="after a rounded design that is not accepted, double the number of nodes until the next one, up to this many (0: round at every node)",
    ),
    click.option(
        "--ar-order-children/--no-ar-order-children",
        default=_AR.order_children,
        show_default=True,
        panel=_PANEL,
        help="without an objective, explore first the child with the option the scheduler uses most",
    ),
    click.option(
        "--ar-lazy-pruning/--no-ar-lazy-pruning",
        default=_AR.lazy_pruning,
        show_default=True,
        panel=_PANEL,
        help="discard a node whose inherited best case cannot improve the optimum, without checking it",
    ),
]
