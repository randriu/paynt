"""AR with a relative error prunes a family whose best case does not beat the optimum by the error."""

import paynt.parser.sketch
import paynt.synthesizer.synthesizer

from tests.helpers.models import get_sketch_paths


def test_ar_prunes_within_the_relative_error(tmp_path):
    """The optimum of Pmax on models/tests/generic-maze is 0.837657.

    With a known optimum of 0.8 and a relative error of 0.3, a design must reach 1.04 to count: none can, so the whole family is pruned, though a design
    improves on 0.8 without the error.
    """
    props_path = tmp_path / "pmax.props"
    props_path.write_text('Pmax=? [!"traps" U "goal"]\n')
    sketch_path = get_sketch_paths("tests/generic-maze")[0]
    for relative_error, improves in [(0, True), (0.3, False)]:
        factory, task = paynt.parser.sketch.Sketch.load_sketch(sketch_path, str(props_path), relative_error=relative_error)
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "ar")
        assignment = synthesizer.synthesize(optimum_threshold=0.8, print_stats=False)
        assert (assignment is not None) == improves
