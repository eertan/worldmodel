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

- **Three-step look-ahead was not established by this run.** It was run on 150 cases only because
  it was slow (about 1.7 s per decision). On those cases it solved 144 against 140 for two steps,
  too small a difference to call. The follow-up sweep below settles it.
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

## Phase 2 follow-up: faster planner and robustness sweep

Planner changes:

- **Beam pruning.** Levels above the last expand only the 6 most promising actions per belief,
  ranked by a one-step look-ahead. On 300 cases at depth 2 this scored 87.0% against 87.3% for
  full search, in half the time. Three-step look-ahead now takes about 0.3 s per case.
- **Training is about 2.5x faster** (165 s) from larger batches during data collection.

Sweep (`pipeworld/robustness.py`, raw numbers and per-case results in `results/robustness.json`):
seven simulated worlds, a separate model trained in each on its first 30,000 cases, tested on
1,000 later cases. Success rate:

| World | Oracle | Runbook | 1 step | 2 steps | 3 steps |
|---|---|---|---|---|---|
| Default, seed 7 | 96.5% | 77.0% | 79.2% | 86.3% | 89.1% |
| Default, seed 21 | 98.6% | 79.0% | 85.8% | 89.5% | 92.0% |
| Default, seed 33 | 98.2% | 77.2% | 82.0% | 86.1% | 89.4% |
| 3x observation noise | 96.5% | 72.0% | 76.7% | 86.4% | 88.7% |
| Many recurring exceptions | 96.4% | 73.9% | 83.5% | 86.6% | 88.2% |
| Drift, 1 source change per ~100 cases | 97.9% | 80.6% | 85.4% | 90.7% | 92.3% |
| Loose deadline, 6 h | 99.2% | 89.3% | 99.2% | 99.6% | 99.3% |

Differences on the same cases, in points, with standard errors:

| World | 3 steps minus runbook | 2 steps minus 1 | 3 steps minus 2 |
|---|---|---|---|
| Default, seed 7 | +12.1 ± 1.4 | +7.1 ± 1.0 | +2.8 ± 0.8 |
| Default, seed 21 | +13.0 ± 1.4 | +3.7 ± 0.9 | +2.5 ± 0.8 |
| Default, seed 33 | +12.2 ± 1.4 | +4.1 ± 0.9 | +3.3 ± 0.8 |
| 3x observation noise | +16.7 ± 1.5 | +9.7 ± 1.1 | +2.3 ± 0.9 |
| Many recurring exceptions | +14.3 ± 1.5 | +3.1 ± 0.8 | +1.6 ± 0.8 |
| Drift | +11.7 ± 1.3 | +5.3 ± 0.9 | +1.6 ± 0.8 |
| Loose deadline, 6 h | +10.0 ± 1.0 | +0.4 ± 0.3 | -0.3 ± 0.3 |

What this establishes:

- **Look-ahead beats the runbook in every world,** by 10 to 17 points.
- **Under the 3-hour deadline each extra step helps,** up to three. A fourth step added nothing
  (-0.5 ± 1.1 points on 400 cases, seed 7 only; it used a narrower beam of 4).
- **The gain is largest under heavy observation noise,** where the runbook falls to 72.0% and
  three-step look-ahead holds at 88.7%.
- **With a 6-hour deadline the problem is solved** and depth stops mattering: every look-ahead
  agent matches the oracle at about 99%. Under the 3-hour deadline the remaining gap to the
  oracle is therefore about speed: the planner takes about 125 minutes per case against 65.
- **Training runs differ by a few points.** Two-step look-ahead in the seed-7 world scored 89.8%
  in the first run and 86.3% here (different training data draw, different test subset size).

What it does not establish, and one result that went against expectation:

- **Drift did not hurt the frozen model.** I expected a model without memory to lose ground when
  sources keep changing; it scored 92.3%, as good as any default world. The likely reason is
  that the model was trained across 30,000 drifting cases and so learned behaviour that does not
  depend on any one source's habits. This matters for phase 3: it is not yet shown that knowing a
  source's habits is worth much in this simulator, so memory may have little to add as it is
  configured.
- **Unnecessary escalation is the planner's main failure,** at 6% to 10% of cases under the
  3-hour deadline against 2% to 3% for the runbook.
- **Still no strong model-free comparison,** and still one training run per world.

## Gate before memory: what is source-specific knowledge worth?

Question: memory's job is to carry knowledge about particular sources and situations. How much
does the agent lose without that knowledge? (`pipeworld/ablation.py`, `results/ablation.json`.)

In two worlds, three models were fitted on identical training data and run with three-step
look-ahead on the same 1,000 later cases.

| World | Model can see | Success | Result log loss | Full minus this, points |
|---|---|---|---|---|
| Default, seed 7 | Everything | 89.4% | 0.4325 | |
| | Not the source | 85.8% | 0.4437 | +3.6 ± 1.0 |
| | Not the source or calendar context | 89.1% | 0.4449 | +0.3 ± 0.9 |
| Many recurring exceptions | Everything | 88.2% | 0.4174 | |
| | Not the source | 87.3% | 0.4340 | +0.9 ± 0.8 |
| | Not the source or calendar context | 86.8% | 0.4370 | +1.4 ± 1.0 |

Finding: **source and context knowledge is worth little here, roughly 0 to 3 points of success.**
Forecasts get about 3% to 5% worse without it, mostly for resend requests, file-integrity checks
and schema inspection, but that barely changes decisions.

- The default-world numbers are not monotonic (hiding more hurt less), so differences between
  model fits are about as large as the effect. The standard errors cover case-to-case variation
  only, not variation between fits.
- Likely reason: within a case, a few cheap diagnostics reveal the cause directly, so knowing a
  source's habits in advance mainly changes the order of checks.
- The setup is also unrealistically generous to a model without memory: 6 sources and 30,000
  training cases is about 5,000 incidents per source, where a real team sees a few a week across
  dozens of feeds.

Consequence: as configured, this simulator cannot show a benefit from memory, because there is
almost nothing for memory to recover. Building phase 3 on it would produce a null result that
says nothing about the hypothesis. A decision is needed on how to proceed (see chat log /
next entry).

## Gate in the realistic regime: perfect habit knowledge does not improve decisions

Simulator change (option chosen after the ablation above): a `REALISTIC` setting with 60 sources,
habits redrawn so each source has about 50 incidents per regime, much wider differences between
sources, and source-specific repair behaviour (resends that return the same defect, varying
dedupe risk, verification blind spots). Off by default; earlier settings are unchanged except
that the verifier now also accepts escalation when a truncated file survives two resend attempts
(default-world runbook 76.5% -> 76.9%, oracle 97.3% -> 97.4%; tables above predate this).

Gate: fit models on identical data, hand one of them each source's true current parameters, and
see what that is worth. Tree model, look-ahead with beam 6.

First run, 1,000 cases per seed, three-step look-ahead (`results/gate_first_run_confounded.json`):

| Model can see | Seed 7 | Seed 21 | Result log loss |
|---|---|---|---|
| No source knowledge | 88.3% | 85.3% | 0.457 / 0.455 |
| Source identity only | 81.3% | 80.4% | 0.475 / 0.473 |
| Source identity and perfect habits | 81.3% | 80.4% | 0.427 / 0.420 |
| Runbook | 71.2% | 70.4% | |
| Oracle (reads the faults) | 93.1% | 92.2% | |

That run was confounded: the "perfect habits" model also kept the source identity, which hurts
on its own. Follow-up on 500 cases of seed 7 with the missing variant:

| Model can see | 2 steps | 3 steps | Unnecessary escalation (3 steps) |
|---|---|---|---|
| No source knowledge | 89.4% | 90.2% | 4.8% |
| Source identity only | 79.6% | 82.0% | 11.2% |
| Source identity and perfect habits | 80.0% | 82.0% | 12.6% |
| Perfect habits, no source identity | 83.0% | 87.6% | 8.2% |

Findings:

- **Look-ahead carries over to the harder setting:** 85% to 90% with no source knowledge against
  70% to 71% for the runbook.
- **The source identity hurts by 5 to 8 points.** With 60 sources whose habits keep changing, the
  model learns stale per-source patterns. Identity is the wrong way to carry source knowledge.
- **Perfect knowledge of current habits improves forecasts by about 7% and does not improve
  decisions.** Without the identity it scored 87.6% against 90.2% for no source knowledge at all
  (500 cases, so the 2.6-point deficit is within about 1.5 standard errors).
- **There is little room left in success rate.** The model with no source knowledge is 3 to 7
  points below an oracle that reads the hidden faults themselves, which is a stronger advantage
  than knowing habits. The large remaining gap is time: about 120 minutes per case against 72.

Interpretation, not yet separated:

1. The domain is diagnosable within each case. Cheap checks reveal what the agent needs, so prior
   knowledge of a source adds little. If so, memory cannot help here whatever model is used.
2. The tree model cannot use the extra features: its value estimates get worse with 21 more
   inputs (unnecessary escalations rise from 4.8% to 8.2%) even as its forecasts get better.

Unexplained: "source identity only" and "source identity and perfect habits" had exactly equal
success counts in all three runs at three steps (813/813, 804/804, 410/410) while disagreeing on
about 15% of individual cases and differing on every other measure. No mechanism found; the
third run is not independent of the first. Treat with suspicion.

### The same gate under a 2-hour deadline

Exploratory, chosen after seeing the results above. With two hours the agent cannot afford every
check, so prior knowledge should matter most here. Seed 7, 1,000 cases, three-step look-ahead
(`results/gate_deadline_120.json`):

| Model can see | Success | Unnecessary escalation | Result log loss |
|---|---|---|---|
| No source knowledge | 56.1% | 31.9% | 0.478 |
| Source identity only | 50.8% | 38.0% | 0.500 |
| Source identity and perfect habits | 51.3% | 37.2% | 0.449 |
| Perfect habits, no source identity | 52.3% | 37.1% | 0.439 |
| Runbook | 52.5% | | |
| Oracle (reads the faults) | 79.4% | | |

- **Habit knowledge does not help here either:** -3.8 ± 1.5 points against no source knowledge,
  again with better forecasts (about 8% lower loss).
- **A new gap appears.** Under time pressure the tree planner is barely better than the runbook
  (56.1% against 52.5%) and far below the oracle (79.4%). It escalates a third of all cases. Part
  of that is the objective: escalating scores 0 and running out of time scores -0.5, so when time
  is short escalation is the rational choice under the stated utilities.
- The exact tie between the two source-identity variants did not recur (508 against 513).

### Conclusion on memory in this domain

Three gates (default world, realistic world, realistic world under time pressure) all show that
knowing a source's habits improves forecasts and does not improve decisions with the tree model.
Decision taken with the user:

- Do not build the memory system for pipeline triage unless a gate shows at least 3 to 5 points
  on success, or a clear gain in time per case.
- Rerun the gate on the neural model once it exists (about half an hour); expected to look
  similar, since the ceiling is set by the domain.
- Keep the memory hypothesis itself open. It should be tested in a domain where history is the
  only source of information. A consumer-journey (marketing incrementality) domain is the
  candidate; public datasets noted so far, from memory and unverified: X5 RetailHero, Criteo
  Uplift, Hillstrom, Lenta, KuaiRand, Open Bandit, Starbucks rewards (simulated).

## Course correction: the tree model was a first stage, not the destination

The agreed plan was a tree model as a short first stage, then a deep model, because the aim is a
proper world model with multi-step look-ahead. The tree stage ran longer than planned (robustness
sweep, ablation, gate), and the "next" list had the neural model last. That order was wrong and
is corrected below. The tree model's job is done: it showed the simulator is learnable, that
look-ahead works, and how forecasts hold up with depth. It stays as the baseline the neural model
must match or beat.

Two separate decisions, to keep them apart:

- **Deep model: agreed, and next.** A small neural network over typed state and action, trained on
  multi-step rollouts of its own predictions.
- **JEPA-style training objective: deferred.** Advised against for the current tidy typed inputs
  and accepted. It becomes worthwhile if observations are made realistic (raw job logs, free-text
  notes), and could then be a second proof point.

## Neural world model and a prior-guided planner

### The neural model (`pipeworld/neural.py`)

- An encoder maps the typed belief to a 128-dimensional latent. A learned transition moves the
  latent forward given an action and its result. Heads read off: the result of each action,
  whether closing or escalating now would be right, the value of carrying on, and a policy prior.
- Training unrolls the transition five steps from each starting belief and applies every loss at
  every step, so the heads are trained on latents the model rolled forward itself. A consistency
  term pulls each rolled latent toward the encoding of the belief actually reached.
- Same interface as the tree model. The planner was refactored to work on an abstract planning
  state (the typed belief for the tree, the latent for the neural model).

### First comparison: the neural model planned much worse

Default world, 1,000 later cases, the original planner (`results/neural_vs_tree.json`):

| Model | 1 step | 2 steps | 3 steps | Unnecessary escalation (3 steps) |
|---|---|---|---|---|
| Tree | 82.6% | 88.1% | 90.4% | 8.2% |
| Neural, tree agent's data | 58.0% | 56.1% | 61.2% | 34.5% |
| Neural, own data | 59.4% | 71.4% | 74.1% | 19.5% |

What worked: the latent rollout is faithful. Rolling the latent five steps predicts results as
well as re-encoding the real belief at each step (loss 0.354 against 0.374). One-step forecasts
were slightly worse than the tree's (0.449 against 0.432).

### Diagnosis: a planner weakness, not a prediction one

My first hypothesis, miscalibrated stopping and value estimates, was wrong: on held-out data they
are about as well calibrated as the tree's. The neural agent was looping on cheap actions
(checking credentials 20 times running, for example) until time ran out, then escalating.

- Cheap wasted steps cost almost nothing under the objective (a 2-minute check is about 0.001).
- With many near-equal options, taking the highest estimate mostly picks estimation error.
- The tree's sharper estimates masked this. Sharpening the neural value head barely helped
  (59.5% to 64.5% at two steps) and deeper search made it worse, which is what a planner problem
  looks like. The user called this correctly.

### Planner changes

1. **Predictable checks are ruled out.** A diagnostic whose result the model predicts with over
   95% confidence reveals nothing and changes nothing, so it is dominated. Small gain.
2. **Policy prior.** Both models learn which action a competent agent intends from each belief
   (trained on the action the script or search chose, even where a random one was substituted).
   The search considers only the prior's top 3 actions at every level, plus close and escalate.
3. **Exploration while gathering data.** The agent that gathers training rounds adds 3 random
   actions to the shortlist at each decision. Without this the prior trains on its own shortlist
   and narrows: a run without it dropped the tree to 81.2% at three steps and the neural model's
   own prior to 43.2% (`results/neural_vs_tree_prior.json` is that degraded run).

### Results with the new planner

Default world, seed 7, 1,000 later cases, prior top 3 (`results/gathering_experiment.txt`).
Oracle 96.8%, runbook 75.1%.

| Model and how its data was gathered | Prior only | 3 steps | 4 steps | False resolution (4 steps) | Steps per case |
|---|---|---|---|---|---|
| Tree, full-width one-step gathering | 76.6% | 93.0% | 92.9% | 1.3% | 8.6 |
| Tree, exploring prior-guided gathering | 79.8% | 94.7% | 95.5% | 0.0% | 8.0 |
| Neural, on that tree agent's data | 77.1% | 90.6% | 90.9% | 1.2% | 14.1 |
| Neural, its own exploring gathering | 57.0% | 88.5% | 90.8% | 2.9% | 17.5 |

- **The tree model with the new planner reaches 95.5%,** within about a point of the oracle, with
  no false resolutions in 1,000 cases. Under the old planner it scored 89% to 90% here.
- **The neural model reaches about 91%,** up from 61% to 74%.
- **Search still does the work:** 13 to 34 points over following the prior alone.
- **It is fast:** three-step search over 500 cases takes about 8 s (neural) or 25 s (tree).

Open issues:

- **The neural model is still 4 to 5 points behind the tree** and takes about twice as many steps
  (14 to 17 against 8) and about 30 more minutes per case. Some dithering remains.
- **One world, one training run per row.** Not yet repeated across seeds or in the realistic and
  tight-deadline settings, where the old planner struggled.
- **These numbers come from a one-off script,** saved as a text log. `compare_models.py` now uses
  the same gathering recipe but has not been rerun, so there is no per-case file for this table.

Process notes: one commit message ("Add exploration to prior-guided data gathering") claimed a
change whose patch had failed to apply; the next commit corrects it. The three-way exact tie
noted in the gate section did not recur.

## Sweep: both models with the prior-guided planner across worlds

`python -m pipeworld.sweep results/sweep_default.json default` (about 70 minutes on four cores).
In each world each model gathers its own three training rounds (two-step prior-guided search with
three random extra actions per decision) and is tested on 1,000 later cases. Per-case results are
in the JSON file. The neural model uses the rescaled per-action inputs (log-scaled counts and
recency, plus flags for "just done"); in a separate test on 500 cases those cut its time per case
from 153 to 130 minutes and its steps from 14.8 to 12.9, with success unchanged within noise.

### Default world, three seeds

Success rate (1,000 test cases per seed):

| Policy | Seed 7 | Seed 21 | Seed 33 |
|---|---|---|---|
| Oracle | 96.6% | 98.6% | 98.3% |
| Runbook | 77.3% | 79.4% | 77.5% |
| Tree, prior only | 78.6% | 83.0% | 78.4% |
| Tree, 1 step | 90.7% | 91.3% | 87.8% |
| Tree, 3 steps | 95.6% | 95.5% | 96.4% |
| Tree, 4 steps | 95.5% | 96.3% | 96.9% |
| Neural, prior only | 74.9% | 67.3% | 69.9% |
| Neural, 1 step | 78.3% | 86.4% | 83.6% |
| Neural, 3 steps | 88.3% | 91.6% | 92.7% |
| Neural, 4 steps | 90.6% | 91.7% | 93.6% |

Differences on the same cases (± one standard error):

| Comparison | Seed 7 | Seed 21 | Seed 33 |
|---|---|---|---|
| Tree, 4 steps minus runbook | +18.2 ± 1.3 | +16.9 ± 1.4 | +19.4 ± 1.3 |
| Neural, 4 steps minus runbook | +13.3 ± 1.4 | +12.3 ± 1.4 | +16.1 ± 1.3 |
| Tree minus neural, 4 steps | +4.9 ± 0.8 | +4.6 ± 0.9 | +3.3 ± 0.8 |
| Tree, 3 steps minus 1 step | +4.9 ± 0.8 | +4.2 ± 0.8 | +8.6 ± 1.0 |
| Tree, 4 steps minus 3 steps | −0.1 ± 0.4 | +0.8 ± 0.5 | +0.5 ± 0.5 |
| Neural, 3 steps minus 1 step | +10.0 ± 1.3 | +5.2 ± 1.1 | +9.1 ± 1.1 |
| Neural, 4 steps minus 3 steps | +2.3 ± 0.9 | +0.1 ± 0.7 | +0.9 ± 0.7 |

How the two models differ at 4 steps (range over the three seeds):

| | Tree | Neural |
|---|---|---|
| False resolutions | 0.3% to 0.4% | 1.9% to 2.6% |
| Unnecessary escalations | 2.7% to 4.1% | 3.8% to 7.4% |
| Steps per case | 7.5 to 9.0 | 13.8 to 17.6 |
| Minutes per case | 118 to 130 | 140 to 147 |

- **The 95% holds up.** The tree model scores 95.5% to 96.9% at four steps in all three worlds,
  1 to 2 points under the oracle and 17 to 19 points over the runbook.
- **Look-ahead is what earns it.** Going from one step to three adds 4 to 9 points for the tree
  and 5 to 10 for the neural model. A fourth step adds at most about 1 point for the tree.
- **The neural model is consistently 3 to 5 points behind,** takes roughly twice the steps, and
  closes about 2% of cases wrongly where the tree closes about 0.3%. Its policy prior alone is
  also weaker than the tree's (67% to 75% against 78% to 83%).
- The seed 7 baselines differ slightly from the earlier table (runbook 77.3% against 75.1%)
  because this script draws a different set of test cases from the same world.

### Harder worlds

`python -m pipeworld.sweep results/sweep_hard.json hard` (about 70 minutes). World seed 7,
1,000 test cases each. In the two realistic worlds both models are fit without source identity,
as the earlier gate found it hurts there.

| Policy | 3x observation noise | Realistic (60 changing sources) | Realistic, 2-hour deadline |
|---|---|---|---|
| Oracle | 96.6% | 92.2% | 77.2% |
| Runbook | 72.3% | 71.4% | 49.5% |
| Tree, prior only | 81.4% | 87.1% | 62.9% |
| Tree, 1 step | 81.8% | 87.3% | 50.3% |
| Tree, 3 steps | 94.6% | 92.4% | 71.3% |
| Tree, 4 steps | 94.9% | 92.5% | 72.3% |
| Neural, prior only | 64.3% | 63.2% | 56.4% |
| Neural, 1 step | 67.8% | 79.9% | 64.3% |
| Neural, 3 steps | 87.8% | 85.7% | 71.5% |
| Neural, 4 steps | 88.6% | 86.8% | 71.5% |

Differences on the same cases (± one standard error):

| Comparison | 3x noise | Realistic | Realistic, 2 hours |
|---|---|---|---|
| Tree, 4 steps minus runbook | +22.6 ± 1.4 | +21.1 ± 1.4 | +22.8 ± 1.6 |
| Neural, 4 steps minus runbook | +16.3 ± 1.5 | +15.4 ± 1.5 | +22.0 ± 1.5 |
| Tree minus neural, 4 steps | +6.3 ± 1.0 | +5.7 ± 0.9 | +0.8 ± 1.1 |
| Tree, 3 steps minus 1 step | +12.8 ± 1.1 | +5.1 ± 0.9 | +21.0 ± 1.5 |
| Neural, 3 steps minus 1 step | +20.0 ± 1.5 | +5.8 ± 1.2 | +7.2 ± 1.2 |

At 4 steps:

| | 3x noise | Realistic | Realistic, 2 hours |
|---|---|---|---|
| Tree: false resolutions | 0.6% | 1.7% | 4.3% |
| Neural: false resolutions | 3.9% | 3.3% | 3.5% |
| Tree: unnecessary escalations | 4.4% | 3.9% | 17.7% |
| Neural: unnecessary escalations | 7.5% | 8.2% | 18.8% |
| Tree: steps per case | 9.6 | 9.6 | 8.4 |
| Neural: steps per case | 16.9 | 16.5 | 11.8 |

- **The tree model is at or near the oracle outside the tight deadline:** 94.9% against 96.6%
  under heavy noise, and 92.5% against 92.2% in the realistic world. The oracle is a scripted
  policy that reads the hidden faults, not an upper bound, so matching it is possible.
- **The tight deadline is no longer a failure case.** With the old planner the tree model scored
  56.1% against the runbook's 52.5% there. With the new planner both models score about 72%,
  against 49.5% for the runbook and 77.2% for the oracle. They still escalate 18% of cases that
  could have been fixed; under the objective that costs 0 against −0.5 for a timeout.
- **One-step search can be worse than no search.** Under the tight deadline the tree with one step
  scores 50.3%, below its own prior (62.9%), because it escalates 43% of cases unnecessarily.
  Three steps recover 21 points. Short look-ahead cannot see that a fix is reachable in time.
- **The neural model trails by about 6 points in the noisy and realistic worlds** and is level
  under the tight deadline. Its false resolutions (3% to 4%) and extra steps persist everywhere.
- **One world seed per hard setting,** so these three columns are single runs.

## Memory gate rerun with the prior-guided planner

`python -m pipeworld.gate results/gate_prior_planner.json` and the same with a 120-minute
deadline (`results/gate_prior_planner_deadline_120.json`). Tree model, realistic world, two
seeds, 1,000 test cases each, three-step prior-guided look-ahead. This was the agreed checkpoint:
build memory here only if perfect knowledge of each source's current habits is worth 3 to 5
points or a clear saving in time.

| Variant | Seed 7 | Seed 21 | Seed 7, 2 hours | Seed 21, 2 hours |
|---|---|---|---|---|
| Oracle | 93.1% | 92.2% | 79.4% | 78.6% |
| Runbook | 71.2% | 70.4% | 52.5% | 53.1% |
| No source knowledge | 91.0% | 90.2% | 70.6% | 72.2% |
| Source identity only | 89.4% | 86.7% | 67.4% | 69.0% |
| Source identity and perfect habits | 88.5% | 88.6% | 68.2% | 68.8% |
| Perfect habits, no identity | 91.6% | 90.3% | 69.8% | 69.8% |
| Perfect habits minus no source knowledge | +0.6 ± 0.9 | +0.1 ± 0.8 | −0.8 ± 1.1 | −2.4 ± 1.0 |

| | Seed 7 | Seed 21 | Seed 7, 2 hours | Seed 21, 2 hours |
|---|---|---|---|---|
| Result log loss, no source knowledge | 0.460 | 0.460 | 0.480 | 0.474 |
| Result log loss, perfect habits | 0.421 | 0.412 | 0.439 | 0.419 |
| Minutes per case, no source knowledge | 129 | 100 | 91 | 91 |
| Minutes per case, perfect habits | 112 | 106 | 89 | 90 |

- **Same answer as before.** Knowing each source's habits perfectly lowers forecast loss by 8% to
  12% and changes the success rate by between −2.4 and +0.6 points. The gate is not met.
- **No consistent time saving:** 17 minutes faster in one world, 6 slower in another, level under
  the tight deadline.
- **Source identity still hurts** by 2 to 4 points when habits keep changing.
- **Decision stands:** memory is not built for pipeline triage. The memory hypothesis stays open
  for a domain where history is the only information.
- Not run with the neural model: it trails the tree in this world and the gate asks what the
  information is worth, which the stronger model answers better.

## Why the neural agent wastes steps, and a stopping margin

Diagnosis on the default world (seed 7), with the neural model fitted on the tree agent's data
and three-step prior-guided search over 500 test cases:

- **35% of the neural agent's decisions (2,247 of 6,475) were taken in a state where closing was
  already correct.** Its own close probability there was high (median 0.96). It carried on with
  cheap actions instead: `CHECK_UPSTREAM` 730 times, `APPLY_HOLIDAY_CALENDAR` 615, `VERIFY_OUTPUT`
  269, `REFRESH_FX` 239, `RERUN_JOB` 200.
- **Its close probability is not the problem.** On those states it is about as well calibrated as
  the tree's (log loss 0.072 against 0.067).
- **The cause is that a pointless action is nearly free.** A 5-minute check costs about 0.003
  under the objective. The neural model correctly predicts that such a check leaves the close
  probability unchanged (average shift under 0.01). The search then takes the best of several
  noisy estimates after the check, and that small upward bias outweighs 0.003.
- **The tree model avoids this by an accident of its training data.** Its close probability falls
  after an imagined pointless action (by 0.01 to 0.10), because in the data, states where an agent
  kept going after the case was fixed were rare and unusual. That is a bias, though a useful one.

Fix: `lookahead(..., margin=m)`. A further action is taken only if it looks better than stopping
now by at least `m`. This is a planner setting. The objective used to score outcomes is unchanged.

Choosing the margin (neural model, 3 steps, cases 1 to 500):

| Margin | Success | Steps per case | Minutes per case |
|---|---|---|---|
| 0 | 86.8% | 12.9 | 130 |
| 0.005 | 88.6% | 11.0 | 121 |
| 0.01 | 89.6% | 10.2 | 116 |
| 0.02 | 90.4% | 9.5 | 112 |
| 0.04 | 90.2% | 9.0 | 108 |

Check of margin 0.02 on cases 501 to 1,000, which were not used to choose it:

| Model | Search | Success, no margin | Success, margin 0.02 | Difference | Steps, no margin | Steps, margin |
|---|---|---|---|---|---|---|
| Neural | 3 steps | 84.6% | 87.0% | +2.4 ± 0.8 | 13.0 | 9.3 |
| Neural | 4 steps | 84.6% | 87.6% | +3.0 ± 0.8 | 13.6 | 9.8 |
| Tree | 3 steps | 91.6% | 91.2% | −0.4 ± 0.3 | 8.3 | 7.8 |
| Tree | 4 steps | 92.0% | 92.0% | 0.0 | 8.6 | 8.2 |

- **The margin removes most of the neural model's extra steps** (about 13 down to under 10, and
  about 19 fewer minutes per case) and adds 2 to 3 points of success, because fewer cases run
  out of time and get escalated.
- **It does nothing for the tree model's success** and trims its steps slightly.
- **The neural model is still about 4 points behind the tree** with the margin (4.4 ± 1.3 at
  four steps on these 500 cases).
- Caveats: one world and one pair of fitted models. The tree model here is the one saved from an
  earlier gathering run, which scores lower than the sweep's. A rerun of the default sweep with
  margin rows is the across-seed check.

### Across seeds: the margin saves time, not cases

`results/sweep_default_margin.json`: the default sweep rerun with margin rows (the rows without a
margin reproduce the earlier run exactly). Each model gathered its own data. Four-step search:

| | Seed 7 | Seed 21 | Seed 33 |
|---|---|---|---|
| Neural success, no margin | 90.6% | 91.7% | 93.6% |
| Neural success, margin 0.02 | 91.3% | 91.7% | 93.6% |
| Neural steps, no margin → margin | 17.6 → 11.6 | 13.8 → 9.8 | 15.4 → 10.3 |
| Neural minutes, no margin → margin | 142 → 124 | 140 → 126 | 147 → 125 |
| Tree success, no margin | 95.5% | 96.3% | 96.9% |
| Tree success, margin 0.02 | 95.4% | 96.3% | 96.9% |
| Tree steps, no margin → margin | 7.5 → 7.3 | 7.9 → 7.4 | 9.0 → 8.0 |
| Tree minus neural, both with margin | +4.1 ± 0.8 | +4.6 ± 0.9 | +3.3 ± 0.8 |

- **The step and time saving holds in every world:** the neural agent takes 4 to 6 fewer steps and
  14 to 22 fewer minutes per case.
- **The success gain does not hold.** It is 0 to +0.7 points here, against +2.4 to +3.0 in the
  single-world check above. That check used a neural model fitted on the tree agent's data; models
  that gathered their own data seem to waste steps without running out of time.
- **The gap to the tree stays at 3 to 5 points,** so wasted steps were not its cause. What remains
  is the neural model's false resolutions (about 2% against 0.3%) and unnecessary escalations.

### Setup parity: the tree never predicts its own next state

The two models are not doing the same job during search. The tree model predicts only the result
of an action; the imagined next state is then computed exactly by the hand-written belief update
(`bf.advance`). The neural model predicts the result and also produces the next state itself,
with its learned latent transition, for every imagined step. Each real step starts again from
the true belief, so its own predictions are chained for at most the search depth.

Parity test: the same fitted neural network, but imagined states advanced by the hand-written
update and re-encoded, as for the tree. Default world seed 7, both models fitted on the same data
(the tree agent's), 1,000 test cases, margin 0.02. One-off script, not in the repository.

| Model | 3 steps | 4 steps | False resolutions (4 steps) | Steps per case (4 steps) |
|---|---|---|---|---|
| Neural, learned transition | 88.7% | 89.0% | 0.6% | 9.8 |
| Neural, exact belief update | 90.2% | 91.0% | 2.8% | 7.8 |
| Tree (exact belief update) | 92.8% | 92.9% | 1.4% | 8.1 |

- **About half of the gap is the learned transition:** exact minus learned is +1.5 ± 0.9 at three
  steps and +2.0 ± 0.9 at four.
- **The other half is the prediction heads:** tree minus neural with the exact update is
  +2.6 ± 0.8 and +1.9 ± 0.8.
- With the exact update the neural agent takes as few steps as the tree, but closes more cases
  wrongly (2.8% against 1.4%).
- One world and one fitted pair of models.

### Why the tree predicts better in one step: generalisation, not capacity

Question: a neural network is the more flexible model, so why is its one-step error higher? All
results in this log are on cases the models did not train on. This test also measures training
error. Same data for every model (the tree agent's, default world seed 7); training error on
60,000 sampled training rows; held-out error on 3,000 later cases played by the scripted
policies; planning with four-step search and margin 0.02 on 1,000 test cases. One-off script.

| Model | Result log loss, training | Result log loss, held-out | Close log loss, held-out | Planning success |
|---|---|---|---|---|
| Tree | 0.318 | 0.436 | 0.061 | 92.9% |
| Neural, 12 epochs (current) | 0.362 | 0.451 | 0.072 | 89.0% |
| Neural, 12 epochs, one-step training only | 0.359 | 0.441 | 0.068 | 88.7% |
| Neural, 40 epochs | 0.330 | 0.530 | 0.083 | 82.4% |
| Neural, 40 epochs, width 512, 3-layer encoder | 0.232 | 0.773 | 0.184 | 75.0% |

- **The network can fit the training data far better than the tree** (0.232 against 0.318) when
  made larger and trained longer.
- **Doing so makes it much worse on new cases:** held-out error rises from 0.451 to 0.773 and
  planning success falls from 89.0% to 75.0%, with 8.5% false resolutions. This is overfitting.
- **The current 12-epoch setting is in effect early stopping,** and is the best of the four.
- **Training on multi-step rollouts costs little one-step accuracy** (0.451 against 0.441) and
  does not hurt planning.
- Caveats: the held-out set contains only scripted-policy play, so its mix of states differs from
  the training set; the planning results, which do not have that problem, tell the same story.
  One seed per configuration. No regularisation was tried.

Implication: the neural model's gap is about generalisation at this data size (about 317,000
transitions). The levers are regularisation (dropout, weight decay, early stopping on held-out
cases) and more data, not a bigger network.

### Regularisation closes most of the neural model's gap

`NeuralModel` now takes `dropout`, `weight_decay`, and `patience` (early stopping on 10% of the
training episodes, keeping the best epoch's weights). Defaults are unchanged. Same data, test
cases and scoring as the capacity table above. One-off script, one run per row.

| Model | Result log loss, training | Result log loss, held-out | Close log loss, held-out | Planning success | Steps per case |
|---|---|---|---|---|---|
| Tree | 0.318 | 0.436 | 0.061 | 92.9% | 8.1 |
| Neural, current (no regularisation) | 0.362 | 0.451 | 0.072 | 89.0% | 9.8 |
| 12 epochs, dropout 0.1 | 0.369 | 0.439 | 0.067 | 89.5% | 11.0 |
| 12 epochs, dropout 0.2, weight decay 0.05 | 0.376 | 0.433 | 0.066 | 89.4% | 12.0 |
| Early stopping (23 epochs), dropout 0.2, weight decay 0.05 | 0.371 | 0.441 | 0.068 | 89.5% | 11.5 |
| Width 512, 3-layer encoder, early stopping (20 epochs), dropout 0.3, weight decay 0.05 | 0.378 | 0.443 | 0.069 | 91.7% | 10.9 |

- **One-step accuracy now matches the tree.** Every regularised version has held-out result error
  of 0.433 to 0.443 against the tree's 0.436, with higher training error than before.
- **Planning improves most with the larger regularised network:** 91.7% against 89.0% for the
  current model and 92.9% for the tree. The same larger network without regularisation scored
  75.0%.
- **The small regularised networks gain only half a point in planning** despite the better
  one-step error, so one-step error does not fully explain planning quality.
- All regularised versions take one to two more steps per case than the current model.
- One world and one run per row; an across-seed check of the larger regularised network is next.

### Across seeds: on the same data the neural model is within 0.4 to 2.3 points of the tree

`results/neural_regularised_seeds.json` (one-off script). In two more default worlds, the tree
agent gathers the data and all three models are fitted on it. Four-step search, margin 0.02,
1,000 test cases. The seed 7 column repeats the rows above.

| Model | Seed 7 | Seed 21 | Seed 33 |
|---|---|---|---|
| Tree | 92.9% | 96.3% | 96.9% |
| Neural, current | 89.0% | 95.8% | 93.6% |
| Neural, larger and regularised (`neural.REGULARISED`) | 91.7% | 95.9% | 94.6% |
| Tree minus regularised neural | +1.2 | +0.4 ± 0.6 | +2.3 ± 0.6 |
| Regularised minus current neural | +2.7 | +0.1 ± 0.6 | +1.0 ± 0.7 |

- **The regularised network is never worse than the current one** and gains 0.1 to 2.7 points. It
  takes about five times as long to fit (about 18 minutes against 3.5), so it is kept as a named
  preset and the default is unchanged.
- **The remaining gap to the tree is 0.4 to 2.3 points,** down from 3 to 5 in the sweep.
- **Much of the sweep's gap came from the data, not the model.** In seed 21 the current neural
  model scores 95.8% when fitted on the tree agent's data, against 91.7% in the sweep, where it
  gathered its own. The neural agent's own play makes worse training data than the tree agent's.
- The seed 7 tree here is the one from an earlier gathering run and scores lower than the sweep's.

## Why the neural agent's own gathered data is worse

Default world, seed 21, where the contrast was largest. One-off scripts; default neural settings;
four-step search with margin 0.02 on 1,000 test cases; one run per cell.

### Cross-fit: the data is worse, and the neural model is more sensitive to it

| Data gathered by | Tree fitted on it | Neural fitted on it |
|---|---|---|
| Tree agent | 96.3% | 95.8% |
| Neural agent | 94.6% | 91.7% |
| Neural agent, margin 0.02 while gathering | 94.9% | 91.3% |

Using the margin while gathering does not help, so "it learns from its own dithering" is ruled out.

### The gathered rounds

Each round is 6,000 cases played by the latest model with 20% random actions.

| | Tree agent | Neural agent | Neural agent, margin |
|---|---|---|---|
| Good outcome, rounds 1 / 2 / 3 | 60.7% / 70.2% / 73.7% | 49.8% / 56.4% / 56.3% | 52.6% / 61.9% / 66.4% |
| Timeouts, round 3 | 12.1% | 23.5% | 13.7% |
| `VERIFY_OUTPUT` per case, rounds 1 / 2 / 3 | 1.19 / 0.88 / 0.59 | 0.64 / 0.49 / 0.48 | 0.53 / 0.42 / 0.36 |
| `APPLY_HOLIDAY_CALENDAR` per case, round 3 | 0.17 | 1.09 | 0.53 |

- The gap opens in round 1, when both models have been fitted on the same scripted data.
- Without the margin the neural agent stops improving after round 2.
- The neural agent verifies the output about half as often in round 1.

### Which part is damaged: the stop-and-value estimates and the prior, not the predictions

Two fits of the neural model, one on its own data and one on the tree agent's, with parts swapped
between them. To allow swapping, imagined states are advanced by the exact belief update.

| Configuration | Success | False resolutions |
|---|---|---|
| All parts from the own-data fit | 91.4% | 3.0% |
| All parts from the tree-agent-data fit | 94.8% | 1.1% |
| Own-data fit, result predictions swapped in | 91.4% | 3.0% |
| Own-data fit, prior swapped in | 94.0% | 1.8% |
| Own-data fit, stop and value estimates swapped in | 94.3% | 1.7% |
| Tree-agent-data fit, result predictions from own-data fit | 95.0% | 1.0% |
| Tree-agent-data fit, prior from own-data fit | 94.6% | 2.0% |
| Tree-agent-data fit, stop and value from own-data fit | 92.8% | 2.9% |
| Own-data fit, prior shortlist of 6 instead of 3 | 92.3% | 3.6% |

- **The result predictions are unaffected** by which data the model was fitted on. Swapping them
  changes nothing in either direction.
- **The stop-and-value estimates carry the damage:** swapping good ones in recovers 2.9 of the
  3.4 points, and swapping the poor ones into the good fit loses 2.0.
- **The prior matters in one direction:** a good prior recovers 2.6 points for the poor fit, but
  the poor prior costs the good fit only 0.2. A good prior seems to steer the search away from the
  states where the poor value estimates are wrong.
- These are the parts whose training targets depend on how the gathering agent played: the value
  target is the final outcome of that agent's own play, and the prior target is its own choice.

## Reanalyse: relabelling value and prior targets by search

`phase2.reanalyse` relabels every stored situation before each refit, using two-step look-ahead with
the previous model: the value target becomes what search says carrying on is worth, the prior target
becomes what search would choose. Facts (results, minutes, whether closing was right) are untouched.
`blend` mixes the search value with the recorded outcome for rows from the agent's own play. Off by
default (`train(..., relabel=None)`).

Default world, seed 21, each model gathering its own data, 1,000 test cases, margin 0.02:

| Run | 3 steps | 4 steps | Prior only | Steps per case | Good outcome while gathering, rounds 1/2/3 |
|---|---|---|---|---|---|
| Neural, no reanalyse (reference) | 91.6% | 91.7% | 67.3% | about 12 to 14 | 49.8 / 56.4 / 56.3% |
| Neural, reanalyse | 78.2% | 80.0% | 44.6% | 23.5 | 47.7 / 52.9 / 43.9% |
| Neural, reanalyse blended 0.5 | 92.9% | 93.9% | 42.6% | 12.3 | 47.7 / 54.7 / 53.3% |
| Tree, no reanalyse (reference) | 95.5% | 96.3% | 83.0% | about 8 | 60.7 / 70.2 / 73.7% |
| Tree, reanalyse | 88.6% | 90.1% | 78.4% | 11.1 | 60.7 / 61.9 / 61.3% |

(Reference rows without margin for 3 steps and prior only; neural on the tree agent's data: 95.8%.)

Reading:

- Pure reanalyse hurts both models (neural 12 points, tree 6). Unnecessary escalations rise to
  17% (neural) and 9% (tree) and the neural agent takes twice as many steps. This looks like the
  known failure of bootstrapping from one's own search: the value of carrying on is a maximum over
  noisy estimates, so it drifts upward with each round. Not verified directly.
- Blending the search value half-and-half with the recorded outcome removes the damage and gives
  the neural model +2.2 points with 4 steps (91.7 to 93.9), about half of the gap to what it reaches
  on the tree agent's data (95.8). One seed; roughly two standard errors at best.
- The relabelled prior is worse on its own in every run (neural 67 to 43-45%, tree 83 to 78%), and
  gathering quality did not improve. The search still works on top of it because it only needs the
  right action somewhere in the top three. The gain in the blended run therefore comes from the
  value targets, not from the prior.

### Across seeds: the blended gain for the neural model does not hold

Neural, own gathering, plain against blended 0.5, paired on the same 1,000 test cases (margin 0.02):

| Seed | Plain, 4 steps | Blended, 4 steps | Difference (3 steps / 4 steps) | Prior only, plain / blended | Minutes, plain / blended |
|---|---|---|---|---|---|
| 7 | 90.0% | 91.0% | +1.2 ± 0.9 / +1.0 ± 0.9 | 61.4 / 46.8% | 141 / 124 |
| 21 | 91.7% | 93.9% | about +2.2 (not paired) | 67.3 / 42.6% | - / 132 |
| 33 | 92.8% | 91.3% | +0.3 ± 0.9 / -1.5 ± 0.9 | 69.1 / 67.6% | 138 / 124 |

Average about +0.6 points: within noise. Blended runs are about 15 minutes per case faster on seeds
7 and 33. Gathering quality is unchanged, and the relabelled prior is worse on its own.

Tree with blending, seed 21: 96.4% with 3 and 4 steps (plain 95.5 / 96.3), 7.0 steps per case
(plain 7.9), and the prior alone reaches 93.5% (plain 83.0%). Gathering 60.7 / 68.8 / 74.5%
(plain 60.7 / 70.2 / 73.7). So with a model whose values are good, relabelling the prior by search
gives a far better search-free policy; with the neural model's values it gives a worse one. One seed.

Conclusion: reanalyse does not close the neural model's gap on its own data. Pure relabelling is
harmful, blended is neutral on success for the neural model. It stays in the code, off by default.
The one clear positive is the tree's prior (93.5% without any search), worth confirming if a fast
search-free policy is wanted.

## Regularised neural model on its own gathered data: no gain, neural gap accepted

Default world, seed 21, `REGULARISED` preset, own gathering, margin 0.02, 1,000 test cases
(41 minutes to train against about 11):

| Run | 3 steps | 4 steps | Prior only | Steps per case | Good outcome while gathering, rounds 1/2/3 |
|---|---|---|---|---|---|
| Neural, plain | 91.6% | 91.7% | 67.3% | about 12 to 14 | 49.8 / 56.4 / 56.3% |
| Neural, regularised | 90.9% | 91.8% | 74.2% | 7.7 | 50.8 / 41.1 / 55.8% |
| Tree | 95.5% | 96.3% | 83.0% | about 8 | 60.7 / 70.2 / 73.7% |

Success is unchanged and 4.5 points behind the tree (standard error about 0.9). The regularised model
takes far fewer steps and has a better prior, but gathers no better. Not run on other seeds: the
agreed rule was to move on if this did not match the tree.

**Decision.** The neural gap on its own data stands at 3 to 5 points in the default world. Tried
and not enough: stopping margin, longer and larger training, regularisation, reanalyse (pure and
blended). The tree model with the prior-guided planner is the working system; the neural model is
kept as the learned-transition variant (within 0.4 to 2.3 points of the tree on the same data).

## Model-free comparison: Q-learning on the same data, no look-ahead

Question: does the world model with look-ahead add anything over an agent that learns action
values directly? `pipeworld/modelfree.py` is fitted Q iteration (batch Q-learning) with LightGBM:
the target for (belief, action) is the best value available from the belief that followed, or the
real outcome if the case ended there. Values of closing and escalating come from the same stop
labels the world model uses. Same features, same 30,000 training cases, same rounds of own play.
It acts greedily; it never predicts a result.

Settings were chosen on 500 tuning cases of the default world, seed 7 (not test cases):

| Variant | Success on tuning cases |
|---|---|
| Regression on case outcomes (0 passes), tree agent's data | 74.2% |
| 3 / 6 / 10 passes, tree agent's data | 77.0 / 55.6 / 8.6% |
| 6 passes, target mixed with the real outcome 50/50, 80/20, tree agent's data | 78.6 / 82.6% |
| Next value only over the 3 most-intended actions, pure / 80/20, tree agent's data | 65.8 / 81.8% |
| Own play, 80/20 | 83.0% |
| Own play, 3 most-intended actions, pure / 80/20 | 75.8 / 77.0% |

Pure Q iteration diverges: values inflate with each pass until the agent never stops and times out.
Chosen: 6 passes, 80/20 mix, own play (`BLEND = 0.8`).

Test cases (1,000 per world), differences paired on the same cases (`results/modelfree_*.json`):

| World | Model-free, own play | Model-free, tree agent's data | Tree, prior only | Tree, 4 steps | Tree minus model-free |
|---|---|---|---|---|---|
| Default, seed 7 | 81.2% | 73.4% | 78.6% | 95.4% | +14.2 ± 1.2 |
| Default, seed 21 | 82.5% | 47.0% | 83.0% | 96.3% | +13.8 ± 1.2 |
| Default, seed 33 | 80.6% | 74.2% | 78.4% | 96.9% | +16.3 ± 1.2 |
| 3x observation noise | 76.8% | 78.2% | 81.4% | 94.8% | +18.0 ± 1.3 |
| Realistic (60 changing sources) | 85.5% | 62.8% | 87.1% | 92.6% | +7.1 ± 1.0 |
| Realistic, 2-hour deadline | 48.7% | 44.9% | 62.9% | 72.8% | +24.1 ± 1.6 |

(Model-free and tree with 4 steps both with margin 0.02; the margin changes model-free success by
under 2 points. Runbook for reference: 77 to 79% default, 71 to 72% harder, 49.5% at 2 hours.)

Reading:

- Look-ahead over the world model beats model-free Q-learning by 7 to 24 points in every world,
  6 to 15 standard errors. Model-free is a few points above the runbook and about level with the
  tree's prior used without search.
- The model-free agent's failures are unnecessary escalations (9 to 18%, 46% at the short
  deadline) against 3 to 4% for the tree (18% at the short deadline). It is also faster per case
  (about 100 against 115 to 125 minutes): it gives up early instead of working the case through.
- Model-free learning from another agent's data is unreliable (47% on seed 21). The world model
  does not have this problem: its result predictions are facts that do not depend on who gathered
  them.

Caveats: one model-free method (tree-based Q iteration), tuned with two short pilots on one seed;
no deep or policy-gradient method tried. The world-model side had far more tuning effort. The gap
is large relative to what more tuning plausibly gives, but that is a judgement, not a measurement.

## Memory test in a new domain: first look at Criteo attribution data

Candidate domain: consumer journeys, where a user's history should be most of the information.
Dataset checked: Criteo Attribution Modeling for Bidding (Hugging Face `criteo/criteo-attribution-dataset`,
653 MB, licence CC BY-NC-SA 4.0: research use only, not for a product). Not stored in the repository.
Scripts: `journeys/criteo_profile.py`, `journeys/criteo_gate.py`.

Profile: 16.5 million ad impressions over 30 days, 6.1 million users, 675 campaigns, about 436,000
conversions, click rate 36% (the sample is enriched). Half of users appear once; 81% of impressions
belong to users with at least 2, 47% with at least 5, 24% with at least 10. Click rate rises from
23% for users with no earlier click to 56% with three or more.

Gate (prediction only): a quarter of users, train before day 21 (2.85 million rows), test after
(1.27 million). LightGBM on the impression's context (campaign, nine anonymised categorical
features, hour, weekday) with and without features of the user's own history up to that moment
(counts, earlier click rate, recency, same-campaign counts, known conversions).

| Target | Context only | Context + user history | History only | Constant |
|---|---|---|---|---|
| Click, log loss (AUC) | 0.6017 (0.692) | 0.5842 (0.718) | 0.6080 (0.671) | 0.6580 |
| Conversion, log loss (AUC) | 0.1539 (0.837) | 0.1522 (0.841) | 0.1849 (0.681) | 0.1953 |

Log loss with history, by number of earlier impressions (0 / 1-2 / 3-9 / 10+): click 0.3 / 1.4 /
4.3 / 7.4% lower; conversion 0.4 / 0.5 / 1.0 / 2.0% lower. Overall 2.9% (click) and 1.0% (conversion).

Reading:

- History helps prediction, more the longer it is, but modestly: about 3% for clicks, 1% for
  conversions. That is smaller than the 8 to 12% seen in pipeline triage, where it did not change
  decisions.
- The context already predicts well, conversions especially (AUC 0.84). The anonymised features
  probably encode user state, so this is not a domain where history is the only information.
- This is logged data with an unknown, non-random ad policy. Decisions cannot be evaluated on it
  directly; that would need a simulator fitted to it or a dataset with randomised actions.

Not a strong case for memory so far. Open: whether to look at a dataset with randomised actions and
user histories (KuaiRand is the known one, short video rather than marketing) or stop here.

## Criteo: the proper memory test (frozen model with and without looked-up recent facts)

Correction to the section above: a user's own earlier impressions are state, not memory. That
test measured the value of a longer view of the state. Memory is what is stored outside the model
and carries facts from other cases, in particular facts newer than the training data.

`journeys/criteo_memory.py`: model trained on days 3 to 13 and frozen, tested on days 21 to 30
(1.27 million impressions). Memory is a store updated nightly: for each campaign, each value of
two context features, and all traffic, the click and conversion rates and volume over the previous
day and previous three days (24 features, built from all 16.5 million impressions). All variants
have the user's own history. A model retrained to day 21 shows what staleness costs.

| Target, log loss (AUC) | Frozen, no memory | Frozen, with memory | Retrained, no memory | Retrained, with memory |
|---|---|---|---|---|
| Click | 0.5871 (0.714) | 0.5868 (0.715) | 0.5843 (0.718) | 0.5839 (0.719) |
| Conversion | 0.1555 (0.833) | 0.1548 (0.834) | 0.1523 (0.841) | 0.1520 (0.842) |

- Memory lowers the frozen model's log loss by 0.05% (click) and 0.45% (conversion).
- There is little to recover: retraining a week later improves it by only 0.5% (click) and 2.1%
  (conversion), and part of that is the retrained model having about 60% more data. Memory recovers
  roughly a tenth to a fifth of that gap.
- The frozen model is no worse on days 26 to 30 than on days 21 to 25, so nothing is drifting over
  this month. No campaign in the test period is new since the freeze.

Conclusion: this data is close to stationary over its 30 days, so a frozen model stays current and
memory has nothing to add. With pipeline triage that makes three tests in two domains where memory
did not earn its place. What has not been tested, because no available data has it: fast change,
entities that appear after training, or gaps of months between training and use.

## Project on hold (3 December 2026)

Paused by decision. Look-ahead over a world model held up (tree model 95 to 97%, against 77 to 79%
for the runbook and 81 to 83% for Q-learning). The two assumptions that made the proposal
distinctive did not: memory added nothing measurable in pipeline triage or on Criteo data, and the
learned latent model stayed 3 to 5 points behind the tree model with an exact state update. The LLM
baseline was not run. A summary with possible reasons and restart conditions was written as a
separate document (not in this repository).

## Next (not scheduled while on hold)

1. ~~Repeat the new planner across seeds and settings~~ Done, see the sweep section.
2. ~~Close the neural model's gap on its own data~~ Stopped: gap of 3 to 5 points accepted, see above.
3. ~~Rerun the memory gate on the new planner~~ Done: same answer, memory is not built here.
4. Memory: not supported in pipeline triage or Criteo data. Decide whether to stop the memory line
   or check one dataset with randomised actions (KuaiRand).
5. LLM baseline (deferred by decision).
6. ~~Stronger model-free comparison~~ Done, see above.
