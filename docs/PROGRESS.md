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
