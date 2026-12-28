"""A SynthesisTask pairs an underlying PCTL specification with the generic synthesis knobs the AR/CEGIS/Hybrid/OneByOne algorithms read.

Each synthesis run constructs its own SynthesisTask, so per-run settings never leak between two syntheses running in the same process. A run updates the
specification (the optimum found so far) on a copy (see runs_on_specification_copy), so that the same task can be solved again.

Constructing a SynthesisTask is the one canonical way to turn a list of raw stormpy properties into a
Specification; every parser should funnel through this (or paynt.specification.property.construct_specification
directly) rather than constructing a Specification by hand.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Generator
from typing import Any, TypeVar, cast

import paynt.result
import paynt.specification.property


class SynthesisTask:
    # whether a run is going on, see specification_copy
    _running = False

    def __init__(
        self,
        properties: list[Any],
        timeout: int | None = None,
        use_exact: bool = False,
        relative_error: float = 0,
        export_synthesis_filename_base: str | None = None,
        disable_expected_visits: bool = False,
        discard_unreachable_choices: bool = False,
        constraint_name: str | None = None,
        costs_threshold: int | None = None,
        costs_file_path: str | None = None,
        forall_pattern: str | None = None,
        verify_robust: bool = False,
        conditional_parameters: str = "shared",
        ar_settings: dict[str, Any] | None = None,
    ):
        self.specification = paynt.specification.property.construct_specification(properties, relative_error, use_exact)
        self.timeout = timeout
        self.use_exact = use_exact
        self.export_synthesis_filename_base = export_synthesis_filename_base
        self.disable_expected_visits = disable_expected_visits
        # PolicyTreeSynthesizer: if set, unreachable choices are discarded from the splitting scheduler
        self.discard_unreachable_choices = discard_unreachable_choices
        # shared custom-constraint framework (paynt.parameter_space.constraints), used by SMPMC and CEGIS
        self.constraint_name = constraint_name
        # CostsConstraint's threshold and sidecar-file path; unused by every other constraint
        self.costs_threshold = costs_threshold
        self.costs_file_path = costs_file_path
        # ExistsForallConstraint on a non-family sketch: regex over parameter names selecting the forall parameters
        self.forall_pattern = forall_pattern
        # SMPMC: independently verify a robust result with AR on the negated specification
        self.verify_robust = verify_robust
        # see paynt.utils.conditional.CONDITIONAL_PARAMETERS
        self.conditional_parameters = conditional_parameters
        # AR's search settings given on the command line, by the name of the SynthesizerAR attribute (see paynt.synthesizer._cli)
        self.ar_settings = dict(ar_settings or {})

    @classmethod
    def from_specification(
        cls,
        specification: paynt.specification.property.Specification,
        timeout: int | None = None,
        use_exact: bool = False,
        export_synthesis_filename_base: str | None = None,
        disable_expected_visits: bool = False,
        discard_unreachable_choices: bool = False,
        constraint_name: str | None = None,
        costs_threshold: int | None = None,
        costs_file_path: str | None = None,
        forall_pattern: str | None = None,
        verify_robust: bool = False,
        conditional_parameters: str = "shared",
        ar_settings: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SynthesisTask:
        """Wrap an already-constructed Specification directly, bypassing property parsing.

        Used when a caller already has a (e.g. copied/negated) Specification in hand rather than a fresh list of raw properties,
        and by Sketch.load_sketch, which builds the Specification itself while parsing the sketch.

        Unlike __init__, silently accepts and ignores unrecognized keyword arguments (**kwargs, unused here):
        Sketch.load_sketch hands the same task_kwargs dict -- every task-relevant CLI option, regardless of
        feature -- to both this constructor and whichever feature-specific task ends up being constructed,
        so this call necessarily receives keys irrelevant to the generic SynthesisTask. They are dropped here.

        Uses cls.__new__(cls) rather than cls(...) purely to avoid constructing-then-discarding an empty
        Specification (paynt.specification.property.construct_specification([]) followed immediately by
        overwriting self.specification) -- not, as in a subclassing design, to preserve a caller's subclass.
        """
        task = cls.__new__(cls)
        task.specification = specification
        task.timeout = timeout
        task.use_exact = use_exact
        task.export_synthesis_filename_base = export_synthesis_filename_base
        task.disable_expected_visits = disable_expected_visits
        task.discard_unreachable_choices = discard_unreachable_choices
        task.constraint_name = constraint_name
        task.costs_threshold = costs_threshold
        task.costs_file_path = costs_file_path
        task.forall_pattern = forall_pattern
        task.verify_robust = verify_robust
        task.conditional_parameters = conditional_parameters
        task.ar_settings = dict(ar_settings or {})
        return task

    @contextlib.contextmanager
    def specification_copy(self) -> Generator[None]:
        """Hold a copy of the specification while a run updates it (the optimum found so far), and the original again afterwards, which stays as it was.

        Every engine of the run reads the copy through the task. A run within a run (an engine that runs another one) shares the copy of the outer run.
        """
        if self._running:
            yield
            return
        original = self.specification
        self.specification = original.copy_for_run()
        self._running = True
        try:
            yield
        finally:
            self.specification = original
            self._running = False

    def get_property(self) -> paynt.specification.property.Property:
        assert self.specification.num_properties == 1, "expecting a single property"
        return self.specification.all_properties()[0]


Run = TypeVar("Run", bound=Callable[..., Any])


def runs_on_specification_copy(run: Run) -> Run:
    """Decorate the run method of a synthesizer (which has a task) so that the run updates a copy of the specification, see SynthesisTask.specification_copy,
    and its result says which specification it is for."""

    @functools.wraps(run)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self.task.specification_copy():
            result = run(self, *args, **kwargs)
        if isinstance(result, paynt.result.Result):
            result.specification = [str(prop) for prop in self.task.specification.all_properties()]
        return result

    return cast(Run, wrapped)
