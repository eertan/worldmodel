# World models and graph memory — why the project paused

Research review · 14 December 2026 · Repository revision `bc3df03`

**The planner worked. The project paused before testing whether an agent could learn what to remember.** The tree-based planner achieved 95–97% verified success in the default simulator. Giving it accurate information about each source's behavior improved forecasts but produced no consistent gain in decisions or time. The team stopped before building the proposed graph memory and retention policy.

The [3 December decision](PROGRESS.md#project-on-hold-3-december-2026) also cited a persistent gap between the neural and tree models. That gap matters for research on learned state transitions. The original memory experiment could still proceed using the stronger tree planner.

**I recommend keeping the tree planner fixed.** First test whether the agent can identify, before taking an action, when historical information will help. Build a retention policy only after demonstrating that selective recall improves outcomes on unseen cases.

## 1. The original research question

The [proposal](../World_Models_and_Graph_Memory_Research_Proposal.md) connected three capabilities.

1. **Prediction.** Learn what an action might reveal or change, how long it might take, and what could go wrong.
2. **Planning.** Compare alternative sequences of actions, including gathering more evidence, acting, waiting, closing a case, or escalating it.
3. **Adaptive graph memory.** Store facts, procedures, and episodes. Track how recalling each record changes forecasts and close planning decisions. Use that history to decide which records to keep active, archive, or promote.

The distinctive claim concerned the third capability. Given a fixed memory budget, could a learned retention policy use a record's past contribution to improve future decisions more than a simple running utility score, episode content alone, or surprise at a single event?

The proposal also called for a comparison with a strong tool-using LLM agent on verified success, consistency, latency, and cost. That comparison remains open.

## 2. What the project built

Across 53 commits beyond the original proposal, the project developed an interactive simulator, two world models, a planner, and a series of controlled comparisons.

| Component | Status | Evidence |
|---|---|---|
| Settlement pipeline simulator with hidden faults, changing sources, and an independent verifier | Completed | [World generator](../pipeworld/world.py), [episodes and verification](../pipeworld/episode.py) |
| Scripted runbook and oracle with access to hidden faults | Completed | [Policies](../pipeworld/policies.py) |
| Tree-based action outcome model | Completed | [Tree model](../pipeworld/model.py) |
| Neural model with learned state transitions | Completed | [Neural model](../pipeworld/neural.py) |
| Branching planner guided by predicted action preferences | Completed | [Planner](../pipeworld/planner.py) |
| Model-free Q-learning comparison | Completed | [Model-free implementation](../pipeworld/modelfree.py) |
| Tests of the value of source-specific knowledge | Completed with the tree model | [Experiment design](../pipeworld/gate.py) |
| Second domain using advertising data | Prediction only | [User history](../journeys/criteo_gate.py), [recent facts](../journeys/criteo_memory.py) |
| Graph-backed recall and learned retention under a fixed budget | Never built | [Proposed work plan](../World_Models_and_Graph_Memory_Research_Proposal.md#5-work-plan-and-contribution) |
| Strong LLM comparison | Deferred | [Remaining work](PROGRESS.md#next-not-scheduled-while-on-hold) |

## 3. Where planning succeeded

In Pipeworld, an agent investigates a missing or incorrect settlement report. Diagnostics can be noisy, repairs can fail, and time is limited. An independent verifier checks the final state. **Success includes both verified resolution and appropriate escalation.** It is therefore different from the percentage of cases the agent repaired itself.

### Default simulator

The following approximate ranges summarize three random seeds with 1,000 held-out cases each. The oracle can see the hidden faults and serves as a reference policy.

| Agent | Verified success |
|---|---:|
| Scripted runbook | 77–79% |
| Model-free Q-learning | 81–83% |
| Neural world model with planning | 90–94% |
| Tree world model with planning | **95–97%** |
| Oracle | 97–99% |

See the [model sweep](PROGRESS.md#default-world-three-seeds) and [saved baseline comparisons](../results/modelfree_default.json). The ranges summarize related experiments with slightly different stopping settings.

### Direct comparison with Q-learning

| Environment | Q-learning | Tree model with four-step planning | Difference in percentage points |
|---|---:|---:|---:|
| Default, seed 7 | 81.2% | 95.4% | +14.2 |
| Default, seed 21 | 82.5% | 96.3% | +13.8 |
| Default, seed 33 | 80.6% | 96.9% | +16.3 |
| Triple observation noise | 76.8% | 94.8% | +18.0 |
| 60 changing sources | 85.5% | 92.6% | +7.1 |
| 60 changing sources, two-hour deadline | 48.7% | 72.8% | +24.1 |

The [default](../results/modelfree_default.json) and [harder](../results/modelfree_hard.json) runs used a stopping margin of 0.02 for both agents. Q-learning often escalated fixable cases early. Under the two-hour deadline, unnecessary escalations occurred in about 46% of cases for Q-learning and 18% for the planner.

The evidence favors planning in this simulator. The team tested one model-free method and spent considerably more time tuning the planner. The results leave open how other methods or a strong LLM agent would perform.

## 4. Why source knowledge did not earn a memory system

### Better forecasts rarely translated into a net gain

Before investing in graph memory, the team set a threshold of a 3–5 percentage point gain in success or a clear time saving. The [experiment](../pipeworld/gate.py) trained separate tree models on the same trajectories. One received the simulator's true current parameters for each source, including fault tendencies and repair behavior. The comparison model received neither those parameters nor source identity. Both used the same planning procedure on matched cases.

| Deadline | Seed | Without source knowledge | With perfect habits | Difference in percentage points | Mean minutes without → with |
|---|---:|---:|---:|---:|---:|
| Three hours | 7 | 91.0% | 91.6% | +0.6 ± 0.9 | 129 → 112 |
| Three hours | 21 | 90.2% | 90.3% | +0.1 ± 0.8 | 100 → 106 |
| Two hours | 7 | 70.6% | 69.8% | −0.8 ± 1.1 | 91 → 89 |
| Two hours | 21 | 72.2% | 69.8% | −2.4 ± 1.0 | 91 → 90 |

Each row covers 1,000 matched cases. The ± values are one paired standard error. Prediction loss fell by 8–12%, but the success threshold was never met. The time saving in the first run did not repeat consistently. Source identity alone also reduced success by roughly 2–4 points as source behavior changed. See the [experiment log](PROGRESS.md#memory-gate-rerun-with-the-prior-guided-planner).

### The averages hide cases where the outcome changed

I compared the saved binary success indicators case by case in the [three-hour](../results/gate_prior_planner.json) and [two-hour](../results/gate_prior_planner_deadline_120.json) results. Each column counts cases where only one model succeeded.

| Deadline | Seed | Only the model with habits succeeded | Only the model without habits succeeded | Net change |
|---|---:|---:|---:|---:|
| Three hours | 7 | 41 | 35 | +6 |
| Three hours | 21 | 34 | 33 | +1 |
| Two hours | 7 | 59 | 67 | −8 |
| Two hours | 21 | 36 | 60 | −24 |
| **Total across runs** | | **170** | **195** | **−25** |

The two models disagreed on success in 365 of 4,000 paired evaluations. The totals describe evaluations across settings. Cases generated from the same seed under different deadlines should not be treated as independent observations.

These counts motivate a question the averages cannot answer. **Could an agent predict when to use source knowledge before it knows the outcome?** The two models were fitted separately, so some differences may come from training variation. Choosing the winning model after seeing each outcome would overstate what any real agent could achieve.

### Three explanations remain plausible

1. **Current evidence often substitutes for history.** A bank may frequently send malformed files after holidays, but a cheap inspection can reveal whether today's file is malformed. Even a much better estimate of the bank's usual behavior may leave the best next action unchanged.
2. **There was limited room for improvement under the normal deadline.** The agent without source knowledge already came within about two points of the hidden-fault oracle. Tightening the deadline opened a larger gap, yet source knowledge still failed to improve success. A ceiling alone cannot explain all four runs.
3. **The model may have used the extra information poorly.** Adding features can change the learned estimates of when to stop, which actions to consider, and how valuable a state is. The experiment did not isolate which of these changes produced the regressions.

The test was a reasonable way to decide whether to fund the next implementation step. Its scope was narrow. Perfect knowledge of a specified set of source parameters does not establish an upper bound on the value of retrieving particular episodes, procedures, or relationships. The team never compared selective recall, record-level usefulness, or competing retention policies.

## 5. Why the neural model fell behind

### The models had different jobs during search

The tree model predicts an action's outcome. A [handwritten update](../pipeworld/belief.py) then computes the agent's next information state. The neural model also learns how to advance its internal state through each imagined step. Errors can accumulate across the search.

A [controlled comparison](PROGRESS.md#setup-parity-the-tree-never-predicts-its-own-next-state) on seed 7 used the same training data and four-step planning.

| Model | Success | False resolutions | Steps per case |
|---|---:|---:|---:|
| Neural with learned transition | 89.0% | 0.6% | 9.8 |
| Same network with exact state update | 91.0% | 2.8% | 7.8 |
| Tree with exact state update | 92.9% | 1.4% | 8.1 |

The exact update recovered about half the success gap in this run. It also increased false resolutions, a trade-off that overall success alone would hide.

### Early search rewarded repetitive checks

The neural agent sometimes repeated a cheap diagnostic until it ran out of time. The [objective](../pipeworld/belief.py) imposed little cost for a two-minute check. With many actions of nearly equal estimated value, search could repeatedly favor an overestimated action.

The team filtered predictable diagnostics, restricted search to three preferred actions plus closing and escalating, and added exploratory actions during data collection. These [planner changes](PROGRESS.md#planner-changes) substantially improved performance. A later stopping margin reduced wasted steps but did little for success.

### The agent's own training data reinforced its weaknesses

In a [seed 21 comparison](PROGRESS.md#why-the-neural-agents-own-gathered-data-is-worse), researchers trained both models on trajectories gathered by each agent.

| Training trajectories gathered by | Tree model | Neural model |
|---|---:|---:|
| Tree agent | 96.3% | 95.8% |
| Neural agent | 94.6% | 91.7% |

The neural model gained 4.1 points when trained on the tree agent's trajectories. During the first collection round, the neural agent verified output roughly half as often. By round three, it timed out in 23.5% of cases, compared with 12.1% for the tree agent.

This matters because the [training data](../pipeworld/dataset.py) records both the action the collector intended and the eventual outcome of its play. A weak collector can teach the next model to prefer poor actions and undervalue states that a stronger policy could recover from.

The researchers then swapped individual components between neural models trained on the two datasets, using exact state updates to make the comparison possible.

| Neural model configuration | Success |
|---|---:|
| All components trained on its own trajectories | 91.4% |
| Replace only outcome predictions | 91.4% |
| Replace only the action preferences used to guide search | 94.0% |
| Replace only stopping and value estimates | 94.3% |
| All components trained on the tree agent's trajectories | 94.8% |

In this experiment, changing the outcome predictor made no difference. Replacing the stopping and value estimates recovered 2.9 of the 3.4 points. The effects overlap and should not be added together.

Regularization brought the neural model within 0.4–2.3 points of the tree on shared data. On its own data, the gap remained around 3–5 points. Longer training, larger models, a stopping margin, and relabeling training examples using search failed to close it consistently. Several diagnostic comparisons used one seed and one-off scripts, so their mechanism should be confirmed before generalizing. See the [training conclusions](PROGRESS.md#regularised-neural-model-on-its-own-gathered-data-no-gain-neural-gap-accepted).

## 6. Why the advertising data did not settle the question

The project next explored approximately 16.5 million advertising impressions from Criteo. The [first experiment](../results/criteo_history_gate.log) found that adding a user's previous impressions reduced click prediction loss by about 2.9% and conversion loss by about 1%. That measured the value of a longer view of the same user's history.

The [second experiment](../journeys/criteo_memory.py) gave every model that user history. It then tested whether a frozen model benefited from a nightly updated store of campaign and context statistics over the previous one and three days. The evaluation covered 1,267,999 impressions from days 21–30.

| Target | Frozen without memory | Frozen with memory | Relative loss reduction | Retrained without memory |
|---|---:|---:|---:|---:|
| Click | 0.5871 | 0.5868 | 0.05% | 0.5843 |
| Conversion | 0.1555 | 0.1548 | 0.45% | 0.1523 |

Lower log loss is better. The [saved results](../results/criteo_memory.log) show small gains from recent facts. Three features of the experiment limit what can be concluded.

- No test impressions involved campaigns first seen after the training freeze.
- Aggregate performance showed little deterioration between the two halves of the test period. That leaves limited evidence of consequential drift, although individual campaigns could still have changed.
- The observations came from an existing ad-selection policy. They cannot directly show what would have happened if an agent had chosen a different sequence of actions.

Retraining also used more data, so its advantage cannot be attributed solely to freshness. The study supports a narrow conclusion about recent aggregate statistics for prediction in this window. It leaves open whether selective recall improves decisions under changing conditions.

## 7. Where the research lost focus

The original contribution depended on observing how a particular memory affected later decisions and using that evidence to allocate scarce storage. Most of the effort went toward improving planning, closing the neural performance gap, and estimating the average predictive value of extra information.

Those experiments established a capable platform. They left two important steps unresolved.

- **Selective use.** The team compared models with and without extra information. It did not test whether an agent could recognize when consulting that information would help.
- **Selective retention.** The team never imposed a memory budget and measured whether records with a useful track record deserved space more than competing records.

Pausing was defensible under the agreed investment threshold. The evidence supports setting aside the particular source-feature approach. The broader hypothesis remains open, and testing it does not require the neural model to beat the tree model.

## 8. Recommended restart

### Experiment 1 — Can the agent tell when to consult history?

Keep the tree planner and its search budget fixed. Rerun the paired cases with decision logs that capture the evidence available at each choice, forecast uncertainty, the gap between the best two actions, and whether recall changes the preferred action. Record the first point where the two plans diverge.

Compare five policies.

1. Never consult source history.
2. Always consult it.
3. Consult it when forecasts are uncertain.
4. Use it when it changes a close planning decision, accounting for the cost of looking it up.
5. Learn when to consult it from earlier paired outcomes.

Use matched initial cases and let each policy experience the consequences of its own choices. Where feasible, train a single model with source features sometimes hidden so recall can be switched on and off without changing model weights. Repeat across training seeds to estimate how much disagreement comes from fitting separate models.

Train the selector on earlier cases. Evaluate it on later cases and unseen seeds using only information available at decision time. Compare against both fixed policies. Report paired uncertainty, false resolutions, unnecessary escalations, timeouts, time per case, and retrieval cost. Set the minimum useful gain and safety limits before evaluation.

**Does selective use deliver a repeatable improvement that justifies building a memory store?** The 170 favorable outcomes alone cannot answer that question.

### Experiment 2 — Establish when remembering matters

Create paired scenarios where two suppliers present identical symptoms but respond differently to the same repair. Earlier interactions reveal which repair is more likely to work. Make reacquiring that evidence costly or occasionally impossible.

Vary recurrence, diagnostic cost, observation noise, how quickly past evidence becomes stale, and the fraction of cases where history changes the best action. Include controls where history is useless or misleading. This separates a failure to exploit useful history from an environment with little useful history to exploit.

### Experiment 3 — Test the proposed retention policy directly

Once recall has measurable decision value, hold the planner, retrieval budget, and storage capacity constant. Compare the following strategies.

| Strategy | Basis for retaining a record |
|---|---|
| First in, first out | Age |
| Frequency | Past use |
| Similarity | Relevance to expected queries |
| Surprise | Prediction error when the record was created |
| Content-only learned policy | The episode itself |
| Running utility | Average measured contribution to later outcomes |
| Proposed learned policy | A record's history of changing forecasts, close decisions, and verified outcomes |

Replay matched later cases with and without individual records or groups of records. Account for the record displaced by each edit. Keep the planner fixed within comparisons and let an independent verifier score the resulting trajectories. The decisive comparison is whether the learned policy beats both running utility and the content-only policy on unseen cases at the same budget.

If that succeeds, return to the deferred LLM comparison and evaluate portability in a second interactive domain.

## 9. Verdict and evidence limits

| Research question | Current answer |
|---|---|
| Can a learned world model support effective planning? | Yes, in Pipeworld. |
| Does planning beat the tested model-free alternative? | Yes, across the six reported comparisons. |
| Can the neural model learn useful dynamics? | Yes, with a persistent gap on its own trajectories. |
| Do source-specific facts improve forecasts? | Yes, in the tested configurations. |
| Do those facts consistently improve verified outcomes or time? | No consistent gain was demonstrated. |
| Can an agent learn when to trust historical information? | Open. |
| Can a graph memory policy learn what to keep or forget? | Untested. |
| Can the system match a strong LLM agent at lower cost and variance? | Untested. |

This review draws on the proposal, implementation, [progress log](PROGRESS.md), and [saved experiment outputs](../results/). The paired outcome counts were independently recalculated from the saved case-level results. The models were not retrained and the full experiments were not independently reproduced. Several diagnostic scripts and the separate pause summary mentioned in the progress log were unavailable in this checkout.
