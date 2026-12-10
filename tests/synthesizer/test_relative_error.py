"""AR with a relative error prunes a family whose best case does not beat the optimum by the error."""

import paynt.parser.sketch
import paynt.synthesizer.synthesizer

from tests.helpers.models import get_sketch_paths


def test_ar_prunes_within_the_relative_error(tmp_path):
    props_path = tmp_path / "pmax.props"
    # its optimum is 0.837657
    props_path.write_text('Pmax=? [!"traps" U "goal"]\n')
    sketch_path = get_sketch_paths("tests/generic-maze")[0]
    # with the relative error of 0.3, a design must reach 0.8 * 1.3 = 1.04, which no probability does
    for relative_error, improves in [(0, True), (0.3, False)]:
        factory, task = paynt.parser.sketch.Sketch.load_sketch(sketch_path, str(props_path), relative_error=relative_error)
        synthesizer = paynt.synthesizer.synthesizer.Synthesizer.for_method(factory.build(), task, "ar")
        assignment = synthesizer.synthesize(optimum_threshold=0.8, print_stats=False)
        assert (assignment is not None) == improves
