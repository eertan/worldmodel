# Research handoff — 14 December 2026

**Start here.** The project remains on hold. The requested review and restart plan are complete. If the owner decides to resume, I would first test whether an agent can tell **before acting** when source history will improve its decision. The existing results justify investigating that question. They do not establish that the agent can do it.

## Scope and working tree

- The owner authorized the checkout, research review, handoff, and committing and pushing both documents to the development branch. No approval is pending. Research implementation and training remain proposals.
- The reviewed code is at [bc3df03](https://github.com/eertan/worldmodel/tree/bc3df03437ffa355323636c1528750a998422ff5), 53 commits ahead of the unchanged `main` base at `8120d91`. This handoff and [RESEARCH_REVIEW.md](RESEARCH_REVIEW.md) are included together in the following documentation commit on `claude/upbeat-hamilton-ix3rze`. Recheck with `git status -sb` on resumption.
- The owner decides whether to restart, the minimum worthwhile gain, and acceptable false-resolution, time, and retrieval costs. Within an authorized experiment the implementer can choose logging structure, test fixtures, and work order. No other worker has an assigned task.

## Evidence and constraints

The [proposal](../World_Models_and_Graph_Memory_Research_Proposal.md) asks whether a record's past effect on forecasts and decisions can guide retention under a fixed budget better than a running utility score or content alone. The [decision log](PROGRESS.md#project-on-hold-3-december-2026) records the pause. The separate pause summary it mentions and several one-off diagnostic scripts were unavailable.

The tree planner achieved 95–97% success in the default world. [Success](../pipeworld/episode.py) includes appropriate escalation. The neural model trailed by 3–5 points on its own trajectories. Keep the tree planner fixed for the first study to isolate the value of information.

The [source-knowledge experiment](../pipeworld/gate.py) compared separately fitted models with and without true current source parameters. Neither variant in the key pair saw source identity. Forecast loss fell 8–12%, yet success changed by −2.4 to +0.6 percentage points without consistent time savings. The historical threshold was a 3–5 point gain or clear time savings. Graph recall and learned retention were never tested. The Criteo study measured prediction only.

## How I would start

### 1. Reproduce the outcome counts without training

Run this from the repository root with Python 3. It uses only saved results and the standard library. The two counts are successes unique to the model with source habits and successes unique to the model without them.

```python
import json
from pathlib import Path

expected = {(180, 7): (41, 35), (180, 21): (34, 33),
            (120, 7): (59, 67), (120, 21): (36, 60)}
observed = {}
for minutes, suffix in [(180, ""), (120, "_deadline_120")]:
    path = Path(f"results/gate_prior_planner{suffix}.json")
    for run in json.loads(path.read_text()):
        outcomes = run["per_case_success"]
        a = outcomes["no source knowledge"]
        b = outcomes["perfect knowledge of current habits"]
        assert len(a) == len(b) == 1000
        observed[minutes, run["seed"]] = (
            sum(y > x for x, y in zip(a, b)),
            sum(x > y for x, y in zip(a, b)),
        )
assert observed == expected
print(observed)
```

There were 170 favorable and 195 unfavorable changes across 4,000 paired evaluations. Same-seed cases can recur across deadlines. The files lack decision traces, so they cannot explain the changes or support training a selector on their own.

### 2. If authorized, instrument one small paired replay

Start with seed 7 and the three-hour deadline. Use the first 50 held-out cases as a debugging sample only. Preserve the original case generation order in [gate.run_world](../pipeworld/gate.py), including the training and calibration draws. Keep three-step search, three preferred actions, and zero stopping margin. Write to a fresh output path because the existing runner overwrites its target.

- Add optional tracing around [lookahead and run_agent](../pipeworld/planner.py). Capture case ID, step, time remaining, chosen action, and the gap between the two best eligible action scores. Reuse computed scores. Keep hidden faults, privileged habits, and final labels out of the selector's inputs.
- Locate the first action disagreement while both policies share the same observations. Let each trajectory evolve independently afterward. Store [verifier](../pipeworld/episode.py) outcomes separately. Inspect examples where each policy wins and where both agree.
- **First milestone:** Demonstrate identical actions and outcomes with tracing enabled and disabled for each fixed policy on the same cases. Add coverage in [planner tests](../tests/test_model_planner.py), run the existing suite, and retain a reproducible command and small comparison report. Check [dependencies](../pyproject.toml) before running. No training environment was verified during the review.

### 3. Decide whether selective recall deserves a larger experiment

Separate training variation from the effect of information. Repeat fits and consider a single model trained with source features sometimes masked. Perfect habits are a diagnostic reference. A deployable selector must use only facts available at decision time. Charge retrieval cost even if a retrieved fact is subsequently ignored.

Compare never consulting history, always consulting it, a simple uncertainty rule, and a learned selector. Train on earlier cases, choose thresholds on validation cases, and reserve fresh seeds for evaluation. Report paired uncertainty, verified success, false resolutions, unnecessary escalations, timeouts, and time and retrieval costs against both fixed policies. Agree on thresholds before viewing final outcomes.

**Decision point.** Advance to fixed-budget retention only if selective use delivers repeatable value within the agreed limits. Otherwise, test whether cheap diagnostics make history redundant by varying their cost and whether recurring cases require different repairs. Include worlds where history is useless. The [review](RESEARCH_REVIEW.md#8-recommended-restart) details the later comparisons.

Keep neural tuning, a graph store, the LLM baseline, and a new advertising study outside this first milestone.

## Verification at handoff

The review's 34 links were checked. The saved counts were recalculated and the snippet above was run against both result files. The handoff links and working tree were checked. Documentation work left code unchanged. Model retraining and simulation tests were outside scope.
