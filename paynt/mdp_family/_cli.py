"""Family-of-environments-synthesis CLI options, composed into paynt.cli.paynt_run via add_options([...])."""

import rich_click as click

_PANEL = "Family-of-environments synthesis"

options = [
    click.option(
        "--policy-tree",
        is_flag=True,
        default=False,
        panel=_PANEL,
        help="for each environment a policy, organized in a tree (AR only), instead of one policy for every environment (robust synthesis, the default)",
    ),
    click.option(
        "--mdp-discard-unreachable-choices",
        is_flag=True,
        default=False,
        panel=_PANEL,
        help="if set, unreachable choices will be discarded from the splitting scheduler",
    ),
]
