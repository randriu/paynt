from __future__ import annotations

import paynt.pomdp._utils
import paynt.result

from paynt.pomdp import synthesizer_iterative_memory


class PomdpSynthesizer(synthesizer_iterative_memory.IterativeMemorySynthesizer):
    def build_result(self) -> paynt.result.Result:
        result = super().build_result()
        if self.best_colored_mdp is not None:
            result.fsc = paynt.pomdp._utils.fsc_of_assignment(self.best_colored_mdp, self.best_assignment)
        return result
