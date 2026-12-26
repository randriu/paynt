"""SMPMC CLI options, composed into paynt.cli.paynt_run via add_options([...])."""

import rich_click as click

_PANEL = "SMPMC"

options = [
    click.option(
        "--smpmc-verify-robust",
        is_flag=True,
        default=False,
        panel=_PANEL,
        help="independently verify a robust result (see --forall) with AR on the negated specification",
    ),
]
