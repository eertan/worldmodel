# Learning What to Do and What to Remember
## Research proposal: world models, planning, and graph memory for narrow-domain agents

*December 2026 · Research design, not an implementation or a claim of demonstrated performance*

### Abstract

A narrow-domain agent often has to decide whether to gather evidence, act, wait, or escalate. The best next action is not necessarily the one a human took on the most similar case. It depends on what that action would reveal or change now, and what options would remain afterward. This proposal combines an action-conditioned world model, a branching planner, and three kinds of graph-backed memory: semantic, procedural, and episodic. The central hypothesis is that **each memory record's accumulated track record — how its recall has changed forecast accuracy and close planning decisions across the cases that used it — lets a separate memory policy decide what to keep active, archive, or promote better than episode content or single-event surprise can, improving future decisions under a fixed memory budget**. The project first establishes what prediction, planning, and recall each contribute; it then tests whether that feedback adds value over a simple running utility score and over a writer that sees episode content alone. Against a strong LLM agent with equivalent information, the target is parity on verified outcomes with lower run-to-run variance and cost, not a higher score.

## 1. Scope and research questions

Start in domains with a bounded vocabulary of parameterized actions, incomplete observations, verifiable goals, and recurring cases whose dynamics can change. The goal is to transfer the **architecture and training recipe**, not to assume one trained model transfers unchanged. A domain specifies its concepts, tools, constraints, and success criteria. It can supply known transitions exactly and leave uncertain outcomes for the model to learn.

Potential domains include resolving exceptions in scheduled workflows, coordinating service appointments under availability and approval constraints, and recovering from fulfillment or inventory discrepancies. A scheduled-report issue is used below because it makes the difference between gathering information and changing the world easy to see. A second domain with a different action structure should test whether the design is more than a customized resolver.

1. **Representation:** Which features and relationships must a compact representation preserve for decisions, and do learned graph representations add value beyond typed features?
2. **Planning:** Does short, branching lookahead improve decisions over direct action selection using the same evidence? Does it beat or complement an LLM planner?
3. **Recall:** Does state-and-action-conditioned retrieval help more than graph traversal and similarity alone?
4. **Retention:** At the same budget, does a per-record track record of forecast and decision effects beat recency and deduplication rules? Does a learned writer using that record beat a simple running utility score, and beat a learned writer that sees episode content alone?
5. **Parity and repeatability:** Does the full agent match a strong LLM agent on verified outcomes within a preset margin, with lower run-to-run variance and cost?

## 2. Proposed architecture

```text
Current observations + case history  →  belief/state encoder
                                        ↓
Domain graph + permitted actions     →  action-conditioned memory reader
                                        ↓
                                 outcome predictions
                                        ↓
                                 branching planner
                                        ↓
                          policy gate → action → observation + verification
                                                       ↓
 Forecasts and errors + planner trace + verified episode
                           → separate memory decision model → validated graph update
                                                       ↓
                                        future recall and planning
```

### State, actions, and predictions

Treat the domain as partially observable [1]. The current observation is not the underlying world state. Represent what was observed, what the agent inferred, what was tried, and what remains unknown. An observation can be stale, absent, or explicitly negative; those cases must stay distinct. Keep action-critical ground truth such as identifiers, versions, permissions, and hard constraints accessible in typed form. A latent vector can summarize uncertain evidence and history without becoming the source of authority.

Encode actions as a type plus bound arguments, not a generic natural-language command. Include diagnostic actions that change what the agent knows, operations that change the world, and explicit choices to wait, verify, or escalate. The world model predicts a **distribution** over the next observation or state change, relevant costs or duration, and progress toward independently verifiable success. It learns action effects rather than merely imitating the historical operator’s next action. MuZero [3] provides a precedent for training dynamics around quantities useful for search rather than reconstructing every observation. Use exact logic for known effects and track uncertainty and training coverage for learned ones. Where action coverage is poor, avoid letting the planner exploit an optimistic forecast [8].

The model's output has the same form as its input, so the planner can feed a predicted state back in and roll forward. Train the learned model on multi-step rollouts of its own predictions, not only on one-step transitions, and measure how forecast accuracy falls with rollout depth; that curve sets the planner's useful horizon.

### Graph-backed memory and representation

| Memory | Record in the graph | Unit the model reads |
|---|---|---|
| Semantic | Entities, relations, versioned definitions, dependencies, source and validity | A relevant typed path or neighborhood |
| Procedural | Action contracts, preconditions, playbook branches, expected effects and checks | An action contract or one applicable branch |
| Episodic | Conditions as observed, actions, observations, failures, outcomes and verification evidence | A transition or short, ordered trajectory fragment |

Keep graph identity, timestamps, source, revision, and scope on each retrieved fragment. Similar records can play different roles: a verified outcome from another case is evidence about possible consequences, not an observation about the current case. A policy or procedure must be authorized separately from its usefulness to a prediction.

Start with explicit graph queries and encodings of types, relations, numerical values, and time, plus text embeddings where notes contain useful free text. Compare this baseline with a relation-aware encoder such as an R-GCN or heterogeneous graph transformer [4, 5]. Encode small fragments rather than pooling the whole graph into a single vector; preserve order for episodes and important paths or roles for graph fragments. Use transferable entity attributes and roles, not only learned IDs. If richer observations warrant a learned latent dynamics model, compare explicit outcome supervision with a JEPA-style prediction objective plus outcome heads [2, 6]. Test whether the representation distinguishes cases with near-identical wording but different permissible or effective actions. An anti-collapse objective such as SIGReg does not ensure this distinction. LeWorldModel [2] also trains on one-step prediction only, and its authors report weaker results in their lowest-diversity environment, which is the regime of a narrow typed domain; a latent variant here would need multi-step rollout losses added. Its ablations do suggest two cheap defaults for any learned predictor: light dropout and a predictor that is not oversized.

### Action-conditioned recall and short-horizon planning

Hold one current belief state for the case. For each candidate action, use the state and action together to rank relevant fragments after exact graph and access filtering. For example, a rerun queries earlier action outcomes under comparable conditions, while a schema inspection queries evidence about version changes and the diagnostic value of that check. The state and memory encoders can use different vector spaces; a scorer or cross-attention layer can learn the relationship. Future-Aware Recall [7] provides a precedent for training recall on predictive utility. Following it, score each candidate fragment by the forecast loss on the realised outcome with that fragment in context, under identical conditions across candidates and relative to a no-memory forecast. Train the ranker toward a target that combines its own score with that utility, so it stays stable when candidates tie. Fuse several standardised cues (graph distance, type match, recency, similarity, and the record's track record) with a query-dependent gate. Credit for single fragments misses those that help only in combination, so score small sets as well. Compare learned ranking against exact-plus-similarity retrieval over the same eligible corpus. Log retrieved record IDs and avoid treating attention weights as proof of usefulness.

Plan over a shallow tree that branches on possible observations. Compare actions by expected verified progress, time and effort, subject to constraints, with uncertainty reflected in the choice to observe or escalate. Evaluate a diagnostic by the decisions it could enable, not just by whether it reduces uncertainty. Execute one step, use the actual observation to update the belief, and replan. At each branch, query recall with the imagined post-action state, and let a learned gate set how much the forecast relies on recalled evidence versus the model [13]. Hypothetical branches never enter the source graph as facts. Keep authorization and execution verification outside the model; the framework does not require a particular kernel or LLM.

*Example:* A report is missing. A late input and a mapping error can produce the same symptom. The planner compares rerunning immediately with checking input freshness and then choosing a repair. An archived episode in which a rerun finished but silently dropped rows may increase the value of checking the mapping. It must not substitute for checking the current output.

## 3. A separate, planner-informed memory decision model

Separate what the writer decides from what trains it. Memory-R1, Mem-α, and MemRSI [10, 12] supply precedents for learned memory management. MemCon [11] connects memory actions to task outcomes, and hybrid episodic control [13] connects episodic memory to planning. Neither comparison isolates the feedback signal proposed here. As evaluated, none of them keeps a utility estimate per record over time, enforces a hard memory budget, or uses paired replay with and without an edit; MemCon chooses an operation type, not a record, and its authors note that maintenance is credited only with the current task. Two practices carry over: hold the resolver fixed while fitting the writer, and rank candidate edits against each other from the same starting state [10]. A writer can choose to **index, link as supporting evidence, consolidate a duplicate in the active view, archive, or propose removal from active recall**. Start with episodic memory. Preserve source evidence according to retention and access rules. Changes to semantic facts require qualified evidence and version handling; changes to approved procedures require separate authority. A model may propose either, but one episode does not establish a new rule.

Give the writer the verified transition or episode, nearby graph records, the current memory budget, and structured signals from:

- **The world model:** the prediction made before the action, the observed discrepancy, uncertainty, and whether the action was poorly supported by training data.
- **The planner:** the alternatives considered, the selected action and its margin over the next option where meaningful, the evidence available, and checks it did not consider when those omissions can be established. Trace fields are features, not evidence that any one record caused the choice.
- **The environment:** actual verification, including delayed failures, no-ops, inconclusive outcomes, and reversals.

Signals arrive at two times. At write time, surprise raises a candidate for retention; it does not establish future value. One-off noise can be surprising, while rare, repeatable exceptions can be valuable. After that, each active record accumulates a **track record**: how often it was eligible and recalled, the change in forecast error against recorded outcomes with and without it, and how often its presence changed the selected action where the planner's margin was small. The track record, not the initial surprise, drives later edits:

- **Demote:** a record whose recall persistently worsens forecasts is stale. Archive it from active recall and keep the source evidence. A cluster of such records under the same conditions is evidence that the dynamics changed.
- **Promote:** an episodic pattern that improves forecasts across distinct cases and case families is proposed as a semantic or procedural entry, through the evidence and authority checks above.
- **Keep or consolidate:** records with little use are judged on content, coverage, and budget pressure.

Track-record statistics are selective: a record is scored only on cases where it was recalled, and rarely recalled records have wide uncertainty. Keep counts alongside estimates, and occasionally include or withhold eligible records at random to obtain unbiased comparisons. If memory keys come from a learned encoder, freeze it or re-key on a schedule; otherwise track records attach to keys that have drifted [13].

For a candidate memory edit, estimate its marginal value by running later cases from matched initial conditions with and without the edit. Compare verified success, unnecessary work, and latency at the same memory budget, accounting for any record displaced. Keep model and planner versions fixed *within* a comparison, but let each replay produce its own predictions, actions, and observations. For retrieval credit, compare forecasts with and without a fragment against recorded actual outcomes where the action is the same; use interactive comparisons for decision effects. Test blocks of records as well as individual ones to detect redundancy or complementarity.

Begin with a running utility score per record computed from the track record, with no learning. Then fit a small supervised ranker to the replay comparisons and require it to beat that score. Use later outcomes as training targets, never as inputs at decision time. Consider sequential reinforcement learning only if one-step edit rankings fail because edits interact across cases or delayed credit materially changes the result. Do not use the world model to grade the plans it generated.

State whether the world model continues to train on the case stream. If it does, its weights absorb regularities that episodes would otherwise supply. Evaluate memory under both a frozen and a periodically retrained model, and report how the value of memory varies with time since the last retraining or change in dynamics.

## 4. Data and evaluation

### Data

Use a resettable environment with hidden causes, repeatable initial conditions, action costs, and an independent outcome verifier. Define each fault as an injection, the actions that resolve it, and assertions on the end state. Compose scenarios from at most one fault per mutually exclusive group, and accept a scenario only if its assertions pass after all fixes and fail before the last one [9]. Include prerequisite chains, fixes that need a follow-up step to take effect, and unsolvable cases that require escalation. Add what that benchmark does not model: stochastic outcomes, imperfect diagnostics, action costs, changing dynamics, and fault priors; without them a world model has nothing to learn. Generate trajectories with varied policies, including diagnostic-first, repair-first, and unsuccessful but valid actions. Where feasible, reset to the same underlying condition and try alternatives. Closed-ticket histories are useful for patterns and scenario design, but usually do not identify what would have happened under a different action; operator choice may depend on unlogged information. Historical logs alone are not a substitute for interactive evaluation. Expose the recurrence rate of exceptions, the rate of change in dynamics, and outcome noise as generator parameters, and report results across them; the value of memory depends on these choices. The telecom domain in τ²-Bench [9] is an example of verifiable simulated troubleshooting, not evidence of transfer to this proposal.

Record decision-time observations, eligible actions, chosen action, observation returned, known changes, and verification. Keep an as-of graph and memory snapshot so no test resolution, later revision, or near-duplicate trace leaks into recall or training. Split held-out cases by time and scenario family, including new combinations of familiar factors, ambiguous observations, and changed versions. For a continual-memory evaluation, permit writes only after each case's observed outcome and score subsequent cases in order. Report results by block of the stream, since memory maintenance can cost early and pay off late [11]. Keep the evaluation generator, verifier, and latent causes out of the agents’ inputs.

### Baselines and experimental contrasts

| Question | Compare | Keep fixed |
|---|---|---|
| End-to-end parity | Full proposed agent vs. strong tool-using LLM agent with room to plan, tested for non-inferiority on verified success and compared on variance and cost; add a well-tuned rules/runbook baseline | Same cases, initial facts, eligible source information, action contracts, permissions and verifier; report resource budgets |
| Value of lookahead | Same learned predictor with one-step selection vs. branching search; also use a direct action-policy baseline | Evidence access, action set, and guardrails |
| Value of representation and recall | Typed features vs. learned graph/latent variants; deterministic retrieval vs. action-conditioned ranking; memory-type ablations | Predictor and planner design as applicable, training protocol, corpus and recall budget |
| Value of writing and feedback | Recency/diversity or deduplication rules vs. running per-record utility score vs. learned content-only writer vs. same learned writer plus track record and write-time signals | Same case stream, starting graph, downstream resolver, write operations and memory budget |

For the planning-only comparison, provide the same initial evidence in equivalent forms, including the same preselected memory when isolating the planner. Agents then obtain the observations their own actions produce. For the memory comparison, share the initial store and eligible episode stream but allow different write and retrieval decisions. Giving both agents identical retrieved records throughout would remove the effect being tested. Give the LLM a competent prompt and equivalent access to facts, not a deliberately weaker interface. Match or report action and inference budgets, and show any quality–cost trade-off. Simple alternatives came close to learned memory managers in prior work: supervised imitation nearly matched reinforcement learning in Memory-R1, and plain retrieval won several tasks in Mem-α [10]. Keep-everything, top-k raw records, recency, and utility-threshold baselines are therefore required, not optional.

### Success criteria

Use independently verified resolution or goal completion as the primary metric. Separately report false resolutions, wrong or unnecessary actions, appropriate escalation, time, tool and inference cost, and policy violations or blocked attempts. Secondary diagnostics are action-outcome calibration, retrieval's effect on decision quality, retention performance at a fixed budget, and performance on rare and changed cases. Use repeated runs on matched scenarios and report uncertainty in paired differences, clustering by case family where appropriate. Set the minimum useful improvement and acceptable safety bounds before final evaluation. Against the LLM agent the test is non-inferiority: verified success within a margin set in advance, with run-to-run variance on identical cases, cost per case, and latency reported as the intended advantages. Measure repeatability with pass^k, the share of cases resolved on all k repeated trials [9].

The critical null result is that **track-record-informed retention does no better than a content-only writer at equal budget**. That may leave a useful learned writer without justifying the coupling. A second null is that the learned writer does no better than the running utility score, which would justify the coupling but not the learned model. If lookahead does not beat one-step selection, or an LLM/runbook achieves the same verified outcomes at lower cost, prefer the simpler solution. A simulator win supports a scoped research claim, not a deployment claim.

## 5. Work plan and contribution

1. **Build the measurement environment.** Define a domain contract, paired scenarios, a versioned graph, an outcome verifier, and competent runbook and LLM baselines. Check that seemingly successful actions can fail verification and that different checks matter.
2. **Establish the planning and representation baseline.** Fit a small typed action-outcome model and compare one-step and branching selection. Introduce a learned graph encoder or JEPA-style objective only in a separate experiment.
3. **Learn recall, then retention.** Compare action-conditioned recall with fixed retrieval. Log per-record track records from the first recall experiment and apply the running utility score. Then use paired later-case rollouts to fit the writer. Run the decisive feedback ablation at matched memory budgets.
4. **Check portability.** Reuse interfaces and evaluation methods in a second domain. Document what required a new domain schema, a new training set, or retraining. Report learning curves, inference costs and failure modes, not just average scores.

The proposed contribution is **an empirical test of whether a memory record's measured effect on forecasts and decisions improves what an agent keeps, archives, and promotes for future decisions**. Learned planning, graph encoders, memory policy learning, and even memory policies trained from task outcomes already exist. None of the references below, as evaluated there, establishes the specific combination of action-conditioned graph recall, a track-record-informed writer, and independently verified improvement on later cases. This is a testable gap, not a claim of priority.

## References and what they support

1. Kaelbling, Littman and Cassandra. [Planning and Acting in Partially Observable Stochastic Domains](https://cs.brown.edu/research/pubs/techreports/reports/CS-96-08.html). Foundation for belief states and actions whose value comes from information.
2. Maes et al. [LeWorldModel](https://arxiv.org/html/2603.19312v3). Action-conditioned latent prediction from pixels, SIGReg and planning on physical-control tasks. Trained on one-step prediction; weaker in its lowest-diversity environment. No evidence here about structured workflow transfer.
3. Schrittwieser et al. [MuZero](https://arxiv.org/abs/1911.08265). Learned dynamics and search with decision-relevant targets, demonstrated in games.
4. Schlichtkrull et al. [Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103). Typed relation-aware graph encoders, evaluated for graph completion and classification.
5. Hu et al. [Heterogeneous Graph Transformer](https://arxiv.org/abs/2003.01332). Type-aware encoding of heterogeneous graphs; an architectural option rather than evidence of planning benefit.
6. Gelada et al. [DeepMDP](https://arxiv.org/abs/1906.02736); Zhang et al. [Learning Invariant Representations for Reinforcement Learning without Reconstruction](https://arxiv.org/abs/2006.10742). Precedents for learning compact representations around dynamics and control rather than reconstruction alone.
7. Kim et al. [Learning What to Recall: Adaptive Multi-Cue Episodic Memory for World Models](https://arxiv.org/abs/2609.34677). Introduces Future-Aware Recall (FAR): trains retrieval on each candidate memory's predictive utility for the realised future, with query-dependent weighting of several cues, in visual world-model settings. Memory writing and forgetting are fixed and left to future work; no issue-resolution validation.
8. Yu et al. [MOPO](https://arxiv.org/abs/2005.13239). Model-based offline RL with uncertainty penalties; relevant to limits of logged action coverage.
9. Barres et al. [τ²-Bench](https://arxiv.org/abs/2506.07982). Verifiable simulated telecom troubleshooting with user and agent actions. Tasks are composed from atomic faults and verified by assertions on the end state; outcomes are deterministic, with no action costs or changing dynamics. Reports the pass^k reliability measure adopted here.
10. [Memory-R1](https://arxiv.org/abs/2508.19828) and [Mem-α](https://arxiv.org/abs/2509.25911). Learned memory management with downstream feedback. In the current Memory-R1 version (v5), replacing an in-context memory manager with the RL-trained one in the same pipeline raised LoCoMo F1 from 37.5 to 45.0 under GRPO, while a supervised-imitation variant reached 42.81; the first version reported different figures. Mem-α shares one global QA reward across all operations in a sequence. The setting was conversational QA.
11. [Memory as a Controlled Process (MemCon)](https://arxiv.org/html/2607.13591v1). A tabular bandit that learns which memory operation type to apply per step from task success and step efficiency. It does not choose which record to act on, uses no planner or world-model signal, and credits maintenance only with the current task's reward; it does not isolate the marginal value of planner signals for retaining individual episodes across cases.
12. [MemRSI](https://arxiv.org/abs/2611.36706). A separate manager with validated memory updates and downstream feedback in conversational memory benchmarks.
13. [Model-Based Episodic Memory Induces Dynamic Hybrid Controls](https://arxiv.org/abs/2111.02104). Precedent for coupling episodic experience with model-based planning: memory is queried with the imagined post-action state and fused with a parametric value through a learned gate. Lookahead is one step deep and the memory stores scalar values with first-in-first-out eviction. Distinct from the proposed graph writer and its evaluation.
