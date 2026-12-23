"""Decision-tree-synthesis CLI options, composed into paynt.cli.paynt_run via add_options([...]).

Kept as a plain list of decorators (not applied here) so importing this module at CLI-startup stays cheap regardless of whether the loaded sketch actually turns
out to be DT-shaped.
"""

import rich_click as click

_PANEL = "Decision tree synthesis"

options = [
    click.option(
        "--tree-depth",
        default=None,
        type=int,
        panel=_PANEL,
        help="decision tree synthesis: tree depth (default 0); a POMDP gets a tree over its observation valuations instead of an FSC when this is given",
    ),
    click.option(
        "--fsc-with-trees",
        is_flag=True,
        default=False,
        panel=_PANEL,
        help="decision tree synthesis of a POMDP: an FSC whose memory nodes (--fsc-memory-size) each decide by a tree of depth --tree-depth",
    ),
    click.option(
        "--tree-enumeration",
        is_flag=True,
        default=False,
        panel=_PANEL,
        help="decision tree synthesis: if set, all trees of size at most tree_depth will be enumerated",
    ),
    click.option(
        "--tree-map-scheduler",
        type=click.Path(),
        default=None,
        panel=_PANEL,
        help="decision tree synthesis: path to a scheduler to be mapped to a decision tree",
    ),
    click.option(
        "--add-dont-care-action/--no-add-dont-care-action",
        default=True,
        panel=_PANEL,
        help="decision tree synthesis: if set, an explicit action executing a random choice of an available action will be added to each state",
    ),
]
