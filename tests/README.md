# PAYNT tests

How to run them is in the main README, section "Testing PAYNT". `pytest tests payntbind/tests` runs both suites in one process.

## Layout

Most folders mirror `paynt/`: `dt/`, `mdp_family/`, `model/`, `parameter_space/`, `parser/`, `pomdp/` (also Dec-POMDPs and POSMGs), `specification/`, `synthesizer/`, `utils/`, and the top-level `test_*.py` files for the top-level modules. The others:

| folder | contents |
|---|---|
| `coloring/` | colorings: `Coloring`, `ColoringGeneral`, `ColoringBuilder`, custom and incomplete colorings, choice formulas |
| `cli/` | the command line: in this process (`test_cli.py`, with the exports read back), or in a process of its own, so that a crash or an abort at exit fails one test |
| `soundness/` | every engine against the reference answers, on tiny and on random sketches, also with universally quantified parameters (`test_random_robust.py`); known wrong answers are expected failures, so that a fix shows up |
| `helpers/` | `models.py` loads the models of `models/`, `reference.py` model-checks every design of a tiny sketch on its own, `engines.py` runs every engine and compares it with that, `formulas.py` makes random coloring formulas, `storm_bugs.py` marks the tests that Storm's bugs make fail |
| `performance/` | larger benchmarks, run by hand, not by pytest |

## Loading models

Every model of `models/tests` that several tests share has a fixture in `conftest.py`, named after its folder (`smpmc_tiny`, `dt_orchard`, ...). The fixture is parsed once per test and has `.factory`, `.task` and `.colored_mdp`.

Other models are loaded with `tests.helpers.models`: `load_sketch(project)` gives `(factory, task)`, `load_colored_mdp(project)` gives `(colored_mdp, task)`. `load_sketch` makes the FSC factory of a POMDP, or its decision-tree factory with `task_kwargs={"tree_depth": ...}`. A synthesizer changes its task, so a test that runs two synthesizers loads the model twice.

## Test models

The models in `models/tests`. "Designs" is the size of the parameter space.

| model | kind | states / choices | parameters / designs | properties | used for |
|---|---|---|---|---|---|
| `smpmc-tiny` | DTMC sketch | 8 / 15 | 3 / 8 | `P>=0.1 [F "done"]`; `optimality.props`: `Pmax`; `sketch.costs` for the costs constraint | SMPMC, constraints, robust synthesis |
| `generic-maze` | DTMC sketch | 183 / 257 | 24 / 9.4e6 | `R{"steps"}min` | model index, scoring, SMPMC theory (an ill-conditioned DTMC) |
| `time-energy` | DTMC sketch; `tree.templ`: MDP | 3 / 7; 3 / 9 | 2 / 9; 1 / 5 (depth 0) | time and energy constraints: `sketch.props` feasible, `infeasible.props` not; `optimality.props`: least energy within 4 hours; `tree.props` for trees | multi-constraint splitting, an objective with a constraint |
| `objective-optimum-violates-constraint` | DTMC sketch | 3 / 4 | 1 / 2 | `P>=0.9` and `R{"cost"}min` | the design best for the objective violates the constraint |
| `max-reward-infinite-designs` | DTMC sketch | 4 / 5 | 1 / 2 | `R{"cost"}max`; `lower.props`: `R>=2.5` | an infinite maximum over the designs |
| `constraint-decided-by-one-design` | DTMC sketches | 3 / 5; 4 / 8 (`hybrid.templ`) | 1 / 3 | a probability and a cost constraint | a constraint satisfied by the best design, not by all |
| `edge-cases` | DTMC sketches; `policy-tree-*.templ`, `step-bounded-family.templ`: MDP families | 3-5 / 3-19 | 1-3 / 1-12 | none: the properties are in `soundness/test_engines.py` and the tests that use them | thresholds equal to a value, goals reached at once or never, degenerate holes, designs that reach a state without a command (skipped), a policy stuck in one environment (robust synthesis), a zero-cost loop that misleads Storm's scheduler, until formulas that differ from reaching the goal, policy-tree merges and a game that cycles, step-bounded properties |
| `conditional` | DTMC sketches, a POMDP (`pomdp.templ`) | 5 / 8; 5 / 9 (`undefined.templ`) | 1 / 2; 1 / 3 | `Pmax=? [F "goal" \|\| F "condition"]`; the others in `soundness/test_engines.py` and `utils/test_conditional.py` | conditional properties: a policy with memory does better than any design (`--conditional-parameters per-phase`), a design that never reaches the condition; `goal-first.templ` and `almost-sure-condition.templ` need Storm's fixes of a crash on a Markov chain and of a scheduler that does not attain the value; `threshold.templ` gets around Storm's threshold decision never finishing for a bound outside (0, 1); `initial-state-2.drn`: an MDP whose initial state is not state 0; `exact.templ`: a value Storm's bisection does not find exactly with a precision above 0; `two-holes.templ`: a node checked against the optimum found before; `pomdp.templ`: a POMDP whose policies do worse than the MDP's best scheduler |
| `jani-retransmission` | DTMC sketch in JANI, `sketch.jani` | 33 / 145 | 2 / 8 | `P>=0.99` and `R{"cost"}min` | sketches in JANI: an integer and a Boolean hole, labels, rewards |
| `prob-goal` | DTMC sketch; `family.templ`: MDP family | 4 / 5; 3 / 6 | 1 / 2; 1 / 3 | `P>=0 [F "goal"]` | the prob0/prob1 constraint |
| `mdp-family-avoid-8-2-easy` | MDP family | 21169 / 89776 | 6 / 3584 | `P>0.9` | policy trees, families in SMPMC, the coloring builder |
| `mdp-family-rocks-4-2` | MDP family | 162 / 594 | 4 / 81 | `P>=1`; `max.props`: `Pmax` | robust synthesis |
| `mdp-family-correlated` | MDP family | 4 / 8 | 1 / 2 | `Pmax`; `min.props`: `Pmin` | robust optimality, with every engine |
| `incomplete-two-targets` | MDP family, incomplete coloring | 3 / 4 | 1 / 2 | two `P>=1` constraints | incomplete colorings |
| `pomdp-family-avoid-smaller` | POMDP family | 14941 / 35616 | 6 / 64 | `R{"rewardmodel_penalty"}min` | POMDP families |
| `pomdp-maze` | POMDP | 15 / 57 | 7 / 16384 (memory 1) | `R{"steps"}min` | FSC synthesis |
| `decpomdp-dectiger` | Dec-POMDP, Cassandra format | 11 / 91 | 6 / 729 | none: the discounted reward of the model | Dec-POMDPs |
| `posmg-mec-test` | POSMG | 4 / 6 | 1 / 3 | `Pmax` | POSMG basics, no memory unfolding |
| `posmg-test-game` | POSMG | 8 / 14 | 3 / 8 | `Pmax` | memory unfolding, every engine against the opponent |
| `dt-maze` | MDP | 15 / 67 | 1 / 7 | `R{"steps"}min` | decision trees, choice formulas |
| `dt-orchard` | MDP | 6869 / 19349 | 1 / 7 | `Pmax` | decision trees, dtnest |
| `dt-pomdp` | POMDP | 37 / 49 | 1 / 5 (depth 0) | `Pmax` | decision trees over observation valuations; a single observable, see `storm_bugs.OBSERVATION_VALUATIONS` |
| `dt-fsc` | POMDP | 9 / 11 | 1 / 11 (depth 0, memory 2) | `Pmax` | decision trees over observation valuations and memory (FSCs), a tree per memory node (`fsc_with_trees`) |

Where the answers the tests expect come from:
- by hand:
  - `objective-optimum-violates-constraint`: cost 2
  - `max-reward-infinite-designs`: 3.0 at EXIT=1
  - `mdp-family-correlated`: worst cases 0.45 and 0.36, worked out in its sketch
  - `smpmc-tiny`: `Pmax` 1.0, with x1=4
  - `time-energy`: the trips of 4 hours, (0,2), (1,1) and (2,0); `tree.props` needs a tree of depth 1; `optimality.props`: 4 units of energy
  - `jani-retransmission`: cost 8.8667 at MAX=2, CODE=true, worked out in its description
  - `constraint-decided-by-one-design`, `edge-cases`, `conditional`, `dt-pomdp` and `dt-fsc`: in the comments of the sketches
- all designs checked one by one: `tests/helpers/reference.py`, with Storm in exact arithmetic; `soundness/test_reference.py` checks it against the answers by hand
- another engine: the decision-tree optima, where AR and SMPMC agree
- solver output, so a regression check only:
  - `pomdp-maze`: 71.93
  - `decpomdp-dectiger`: -19.9987
  - `posmg-test-game`: 0.375 and 0.4395
  - `generic-maze`: 9.04e8, the worst case of an ill-conditioned sub-MDP
  - `dt-orchard`: 0.4845

## Writing tests

- Check a result against something independent of the code under test: a value worked out by hand, all designs checked one by one (`tests/helpers/reference.py`), another engine, or a model check of the returned assignment.
- Say where an expected number comes from. A number copied from PAYNT's output is marked as a regression value.
- The name of a test says what it asserts.
- Docstrings and comments explain the test, not its history.
- Seeds are fixed.
- Tolerances follow from the model checking precision. Exact comparisons only for exact values.
- A timeout or an unknown answer never counts as infeasible.
- Match error messages only for errors a user sees.
- A test takes at most a minute or two. Larger runs belong in `performance/`.

## Random sketches

`soundness/test_random_sketches.py` runs every engine on 25 random sketches. More of them look for new bugs, e.g. `PAYNT_RANDOM_SKETCHES=1000 pytest tests/soundness/test_random_sketches.py -n auto` (3 minutes on 8 cores); `PAYNT_RANDOM_FIRST_SEED` picks other sketches. `soundness/test_random_robust.py` does the same with some holes universally quantified (the same variables). `mdp_family/test_random_families.py` does the same for the policy tree on 25 random MDP families (`PAYNT_RANDOM_FAMILIES`). The stable and latest CI run 500 new ones of each every time, starting from a seed given by the run number. A failure prints the sketch and its properties, and its test id is its seed; once reduced by hand, it becomes a model of `models/tests` with a case in `soundness/test_engines.py`.
