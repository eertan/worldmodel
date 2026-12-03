# worldmodel

> **Status: on hold since 3 December 2026.** See the last sections of `docs/PROGRESS.md`.

Research code for [`World_Models_and_Graph_Memory_Research_Proposal.md`](World_Models_and_Graph_Memory_Research_Proposal.md):
a world model with multi-step look-ahead and a graph-backed memory for agents in a narrow domain.

## Status

The simulator, two world models and a look-ahead planner are built. Across three seeds of the
default simulated world (1,000 held-out cases each), the tree-based model with the prior-guided
planner solves 95.5% to 96.9% and the neural latent model 90.6% to 93.6%, against 77% to 79% for a
scripted runbook and 97% to 99% for an oracle that reads the hidden causes. In harder worlds
(heavy noise, 60 changing sources, a two-hour deadline) the tree model stays 21 to 23 points
above the runbook. Four tests found that memory of source habits would not improve
decisions in this domain, so memory is not built here. Decisions, results and caveats are logged in
[`docs/PROGRESS.md`](docs/PROGRESS.md).

## `pipeworld`: the simulator

A seeded, pure-Python simulator of incidents in a nightly settlement pipeline. Each night the
pipeline ingests a settlement file from a bank or payment processor, posts it to the ledger,
reconciles, and produces a report. A case starts when that report is missing or flagged as wrong,
and the agent has three hours to fix it, or to escalate when it cannot be fixed.

The domain details come from general knowledge of how such pipelines work, not from any
particular company's systems. They should be reviewed by someone who runs one before results are
used to argue for a deployment.

| File | Contents |
|---|---|
| `pipeworld/domain.py` | The 20 typed actions with durations, the 11 faults and their groups, the `Case` record |
| `pipeworld/episode.py` | `Episode` (reset, step, clone) and `verify`, the independent outcome check |
| `pipeworld/world.py` | `World`, which generates the case stream, and `Knobs`, its parameters |
| `pipeworld/policies.py` | Scripted policies: runbook, rerun-first, diagnose-everything, random, and an oracle |
| `pipeworld/evaluate.py` | Compares the policies across generator settings |
| `pipeworld/belief.py` | The agent's belief as a typed feature vector, its update rule, and the objective |
| `pipeworld/dataset.py` | Collects training transitions from scripted policies and from the agent's own play |
| `pipeworld/model.py` | Tree-based outcome model (LightGBM) |
| `pipeworld/planner.py` | Branching look-ahead over the outcome model |
| `pipeworld/phase2.py` | The phase 2 experiment |
| `pipeworld/robustness.py` | The same comparison across world seeds and generator settings |
| `pipeworld/neural.py` | Neural world model with a learned latent state, trained on multi-step rollouts |
| `pipeworld/compare_models.py` | Tree model against neural model through the same planner |
| `pipeworld/sweep.py` | Both models with the prior-guided planner across seeds and harder worlds |
| `pipeworld/modelfree.py` | Model-free comparison: batch Q-learning on the same data, no look-ahead |
| `pipeworld/ablation.py`, `pipeworld/gate.py` | What knowledge of a source's habits is worth |

Properties the later phases rely on:

- **Hidden causes.** Agents see the symptom and what their own actions return. The job log shows
  only the first thing that blocked the run.
- **A completed rerun is not a correct report.** Truncated or duplicated files, silently dropped
  rows, and stale FX rates all produce a report that exists and is wrong.
- **Sources have habits.** Each source has its own fault mix, lateness, and resend reliability,
  plus recurring exceptions tied to a context such as month-end.
- **Replayable cases.** A `Case` is self-contained. The same action on the same case and trial
  sees the same luck whatever was done before it, which keeps with/without comparisons tight.
- **Validity check.** Every generated case is solved when all its faults are fixed and unsolved
  when any one is left.
- **Knobs.** Observation noise, drift, the rate of recurring exceptions, and the deadline are
  generator parameters, and results should be reported across them.

## Running it

```bash
python -m pytest -q
```

```bash
python -m pipeworld.evaluate 4000
```

```bash
python -m pipeworld.phase2 results/phase2_tree.json
```

The phase 2 run takes about 16 minutes on four cores and needs `numpy` and `lightgbm`. The neural model also needs `torch`.

## Baseline (4,000 cases, default settings)

| Policy | Success | False resolution | Timeout | Mean minutes |
|---|---|---|---|---|
| Oracle (reads the hidden faults) | 97.3% | 0.0% | 2.6% | 65 |
| Diagnose everything | 78.2% | 1.1% | 5.9% | 105 |
| Runbook | 76.5% | 4.8% | 15.1% | 102 |
| Runbook without output verification | 70.1% | 20.2% | 9.5% | 85 |
| Rerun first | 48.5% | 31.4% | 19.9% | 86 |
| Random | 3.3% | 56.4% | 26.5% | 97 |

An immediate rerun completes in 45% of cases, and 64% of those reports are wrong.
