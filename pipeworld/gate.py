"""Gate before building memory: what would perfect knowledge of each source's
current habits be worth?

    python -m pipeworld.gate results/gate.json [deadline_minutes]

In the realistic regime (many sources, few incidents on each before its habits
change), four models are fitted on identical data and run with three-step
prior-guided look-ahead on the same later cases. (Runs before the prior-guided
planner existed used plain look-ahead with a beam of 6; their results are kept
in results/gate_*.json.) One is handed each source's true current
parameters, which no real agent could see. Its lead over the others is the
most that memory could recover.
"""

import json
import sys
from dataclasses import replace

from . import belief as bf
from . import planner as pl
from .dataset import collect
from .model import OutcomeModel
from .phase2 import log, result_log_loss, summarise, train
from .policies import Oracle, Runbook, run_episode
from .robustness import paired
from .world import N_HABITS, REALISTIC, World

HABITS = tuple(range(bf.N_FEATURES, bf.N_FEATURES + N_HABITS))
PRIOR_K = 3
VARIANTS = (
    ("no source knowledge", HABITS + (bf.SOURCE, bf.KIND)),
    ("source identity only", HABITS),
    ("source identity and perfect knowledge of current habits", ()),
    ("perfect knowledge of current habits", (bf.SOURCE, bf.KIND)),
)


def run_world(seed, knobs=REALISTIC, n_test=1000):
    world = World(seed=seed, knobs=knobs)
    scripted = world.cases(12000)
    rounds = [world.cases(6000) for _ in range(3)]
    held = collect(world.cases(3000), seed=99, privileged=True)
    test = world.cases(n_test)
    # The agent that gathers the training data cannot see the habits.
    _, data = train(
        scripted, rounds, quiet=True, privileged=True, hidden=HABITS,
        choose=pl.lookahead(2, prior_k=PRIOR_K, explore=3, seed=seed),
    )
    out = {"seed": seed, "variants": {}, "per_case_success": {}}
    for name, make in (("oracle", Oracle), ("runbook", Runbook)):
        outcomes = [run_episode(c, make())[0] for c in test]
        out["variants"][name] = summarise(outcomes)
        out["per_case_success"][name] = [int(o.success) for o in outcomes]
        log(f"seed {seed} | {name:<38} success {out['variants'][name]['success']:.1%}")
    for name, hidden in VARIANTS:
        model = OutcomeModel(hidden_features=hidden).fit(data)
        ll = result_log_loss(model, held)
        n = sum(v["n"] for v in ll.values())
        outcomes = pl.run_agent(test, model, pl.lookahead(3, prior_k=PRIOR_K), batch=64, privileged=True)
        v = {"result_log_loss": sum(x["model"] * x["n"] for x in ll.values()) / n, **summarise(outcomes)}
        out["variants"][name] = v
        out["per_case_success"][name] = [int(o.success) for o in outcomes]
        log(
            f"seed {seed} | {name:<38} success {v['success']:.1%}  false {v['false_resolution']:.1%}  "
            f"bad-esc {v['unnecessary_escalation']:.1%}  timeout {v['timeout']:.1%}  "
            f"{v['minutes']:.0f} min  log loss {v['result_log_loss']:.4f}"
        )
    ok = out["per_case_success"]
    best = "perfect knowledge of current habits"
    out["paired"] = {f"{best} minus {name}": paired(ok[best], ok[name]) for name, _ in VARIANTS[:3]}
    for k, v in out["paired"].items():
        log(f"    {k}: {v['difference']:+.1%} ± {v['standard_error']:.1%}")
    return out


def main(path, seeds=(7, 21), deadline=None):
    knobs = REALISTIC if deadline is None else replace(REALISTIC, deadline=deadline)
    results = []
    for seed in seeds:
        results.append(run_world(seed, knobs))
        with open(path, "w") as f:
            json.dump(results, f)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1], deadline=int(sys.argv[2]) if len(sys.argv) > 2 else None)
