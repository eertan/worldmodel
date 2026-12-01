# Progress log

Running record of decisions, results and open questions. Newest phase last.
The research design is in [the proposal](../World_Models_and_Graph_Memory_Research_Proposal.md);
this file records what was actually done and found.

## Decisions so far

| Decision | Choice | Why |
|---|---|---|
| Central hypothesis | Each memory record's accumulated track record (its measured effect on forecasts and on close decisions) drives what is kept, archived or promoted | A single surprising episode says little that the writer cannot already see; a track record over many uses is new information and cheap to compute |
| Target against an LLM agent | Parity on verified success within a preset margin, with lower run-to-run variance and cost | Usability matters more than beating an LLM; repeatability is the intended advantage |
| LLM baseline | Deferred to the end | Budget will be available; nothing earlier depends on it |
| First domain | Incident triage for a nightly settlement pipeline (fintech) | Silent failures, recurring source-specific quirks, change over time, verifiable outcomes, repairs that need approval |
| Second domain (later) | Reconciliation break resolution | Different action structure and far higher case volume |
| Simulator | Purpose-built, pure Python | τ²-Bench is deterministic, has no costs or drift, and needs an LLM user; replay experiments need microsecond steps |
| World model, first version | Gradient-boosted trees on typed belief features | Cheapest thing that fits the composable-predictor interface; a baseline, not the destination |
| World model, target | A model whose predictions feed back in as inputs, trained on multi-step rollouts, with look-ahead over a full resolution path | Look-ahead is the point of the project |
| Learned graph or JEPA-style encoder | Not now | Typed inputs are already structured; LeWorldModel was weakest in its lowest-diversity environment |
| Deadline per case | 3 hours (6 hours also reported) | See phase 0 caveat below |

## Literature check (December 2026)

All eight recent references were read in full text, except MemRSI (abstract only). Older ones
(MuZero, DeepMDP, MOPO, R-GCN, HGT, POMDP) were not re-read. Findings that changed the plan:

- None of the memory-management papers keeps per-record utility over time, enforces a hard memory
  budget, or uses with/without replay. The recall paper (reference 7) leaves writing and
  forgetting to future work. The gap the proposal targets is real.
- Simple baselines came close to learned memory managers (supervised imitation in Memory-R1,
  plain retrieval in Mem-α), so they are mandatory comparisons.
- Borrowed: fault triples and the two-way validity check from τ²-Bench; pass^k as the
  repeatability measure; utility-trained recall and cue gating from reference 7; querying memory
  with the imagined post-action state from reference 13; block-wise stream evaluation from MemCon.
- Two citation errors in the proposal were corrected (reference 7's title, Memory-R1's figures).

## Phase 0: measurement environment (done)

Built `pipeworld`: 20 typed actions, 11 faults, an independent verifier, scripted policies, and
generator knobs for noise, drift, recurring exceptions and deadline. 20 tests pass. About 375,000
environment steps per second.

Baseline on 4,000 cases at default settings:

| Policy | Success | False resolution | Timeout | Mean minutes |
|---|---|---|---|---|
| Oracle (reads the hidden faults) | 97.3% | 0.0% | 2.6% | 65 |
| Diagnose everything | 78.2% | 1.1% | 5.9% | 105 |
| Runbook | 76.5% | 4.8% | 15.1% | 102 |
| Runbook without output verification | 70.1% | 20.2% | 9.5% | 85 |
| Rerun first | 48.5% | 31.4% | 19.9% | 86 |

An immediate rerun completes in 45% of cases and 64% of those reports are wrong, so "the job
finished" is not evidence of success.

Caveats:

- **The deadline was chosen after seeing results.** With the first choice of six hours the runbook
  scored 88.9%, above the 60–80% target band, because almost any policy finished in time. Three
  hours is a realistic cut-off but it was picked with the numbers in view. Both are reported.
- **Domain details are from general knowledge**, not from a real pipeline. Someone who runs one
  should review the fault list and timings.
- **The oracle is a scripted upper bound**, not a true optimum.

## Phase 2: tree outcome model and branching planner (first results)

Built a belief state from observations only, a LightGBM outcome model, and a planner that
branches on predicted results and feeds predicted beliefs back in. Code: `pipeworld/belief.py`,
`model.py`, `planner.py`, `dataset.py`, `phase2.py`. Raw numbers: `results/phase2_tree.json`.

Setup: one simulated world (seed 7, default knobs, no drift). The model trained on the first
30,000 cases of the stream and was tested on 1,500 later ones. Training data came from the
scripted policies (12,000 cases) plus three rounds of 6,000 cases played by the one-step
look-ahead agent with 20% random actions, about 339,000 transitions in total.

| Policy | Success | False resolution | Unnecessary escalation | Timeout | Mean minutes | Cases |
|---|---|---|---|---|---|---|
| Oracle (reads the hidden faults) | 96.9% | 0.0% | 0.0% | 3.1% | 66 | 1,500 |
| Runbook | 76.2% | 5.9% | 3.0% | 14.9% | 102 | 1,500 |
| Diagnose everything | 78.9% | 1.2% | 14.5% | 5.4% | 106 | 1,500 |
| Learned action values, no model or search | 58.9% | 26.4% | 14.7% | 0.0% | 90 | 1,500 |
| Look-ahead, 1 step | 81.7% | 3.9% | 14.2% | 0.2% | 106 | 1,500 |
| Look-ahead, 2 steps | 89.8% | 0.9% | 9.2% | 0.1% | 128 | 1,500 |
| Look-ahead, 2 steps | 93.3% | 1.3% | 5.3% | 0.0% | 125 | first 150 |
| Look-ahead, 3 steps | 96.0% | 0.7% | 3.3% | 0.0% | 124 | first 150 |

Repeatability on 400 cases, four independent trials each:

| Policy | Solved on a single trial | Solved on all four (pass^4) |
|---|---|---|
| Runbook | 74.2% | 61.5% |
| Look-ahead, 2 steps | 91.3% | 82.0% |

What the results show:

- **Look-ahead depth matters.** One step gives 81.7%, two steps 89.8%, with the same model and
  the same evidence. Two-step look-ahead beats the runbook by 13.6 points on 1,500 cases.
- **The agent's own play was needed as training data.** One-step look-ahead scored 56.5% when
  trained on scripted data alone, then 71.2% and 79.5% after the first two added rounds (on a
  400-case probe). Before that the models misjudged situations the scripts never reach; one
  looped on a cheap action.
- **False resolutions fall sharply,** from 5.9% (runbook) to 0.9%.
- **The model is calibrated on the question that matters most.** Predicted versus observed chance
  that closing now is correct: 0.29/0.31, 0.52/0.50, 0.73/0.75, 0.93/0.93.
- **Forecasts stay useful several steps ahead.** Held-out log loss for a result k steps ahead,
  imagining the results in between (lower is better; second number is predicting from overall
  frequencies):

  | k | Model | Frequencies only |
  |---|---|---|
  | 1 | 0.423 | 0.730 |
  | 2 | 0.500 | 0.740 |
  | 3 | 0.509 | 0.712 |
  | 4 | 0.546 | 0.695 |
  | 5 | 0.543 | 0.678 |

  Most of the loss comes at the first imagined step; the model still beats the frequency
  baseline at five steps.

Caveats:

- **Three-step look-ahead is not established.** It was run on 150 cases only because it is slow
  (about 1.7 s per decision). On those cases it solved 144 against 140 for two steps, which is
  too small a difference to call.
- **One world, one training run.** No repeats across world seeds or training seeds, so there is
  no variance estimate for the model itself. The comparison is not yet run across the noise,
  drift and recurring-exception knobs.
- **The planner is slower per case** (128 against 102 minutes) and escalates unnecessarily more
  often than the runbook (9.2% against 3.0%). It succeeds more because it rarely times out or
  closes a wrong report.
- **The no-model comparison is weak.** It is a single regression of final outcome on belief and
  action, not a tuned model-free method, so "search beats no search" is shown only against that.
- **No memory yet.** The model knows each source's habits only through its weights, and the test
  world has no drift, which is the easy case for a model without memory.
- **Not compared with an LLM agent.** Deferred by decision.

## Next

1. Speed up the planner (batching and pruning of unlikely branches) so three-step look-ahead can
   run on the full test set, and repeat across world seeds and knob settings.
2. Add a stronger model-free comparison.
3. Phase 3: episodic memory and recall, with per-record track records logged from the first run,
   tested in worlds with drift, where a frozen model should lose ground.
4. Replace the tree model with a small neural model trained on multi-step rollouts.
