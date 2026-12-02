"""Both world models with the prior-guided planner, across worlds.

    python -m pipeworld.sweep results/sweep_default.json default
    python -m pipeworld.sweep results/sweep_hard.json hard

In each world, each model gathers its own training rounds (prior-guided search
with exploration) on the first 30,000 cases and is tested on 1,000 later ones.
Per-case results are saved so differences can be tested on the same cases.
"""

import json
import sys
from dataclasses import replace

from . import belief as bf
from . import planner as pl
from .neural import NeuralModel
from .phase2 import log, summarise, train
from .policies import Oracle, Runbook, run_episode
from .robustness import paired
from .world import REALISTIC, Knobs, World

PRIOR_K = 3
GATHER = dict(depth=2, prior_k=PRIOR_K, explore=3)
GROUPS = {
    "default": (
        ("default, seed 7", 7, Knobs()),
        ("default, seed 21", 21, Knobs()),
        ("default, seed 33", 33, Knobs()),
    ),
    "hard": (
        ("3x observation noise", 7, Knobs(noise=3.0)),
        ("realistic (60 changing sources)", 7, REALISTIC),
        ("realistic, 2-hour deadline", 7, replace(REALISTIC, deadline=120)),
    ),
}
N_TEST = 1000
MARGIN = 0.02  # chosen on 500 cases of the default world, seed 7; see docs/PROGRESS.md


def run_world(label, seed, knobs):
    world = World(seed=seed, knobs=knobs)
    scripted = world.cases(12000)
    rounds = [world.cases(6000) for _ in range(3)]
    test = world.cases(N_TEST)
    hidden = (bf.SOURCE, bf.KIND) if knobs.n_sources > 20 else ()  # identity hurts when habits keep changing
    out = {"label": label, "seed": seed, "policies": {}, "per_case_success": {}}

    def record(name, outcomes):
        s = summarise(outcomes)
        out["policies"][name] = s
        out["per_case_success"][name] = [int(o.success) for o in outcomes]
        log(
            f"{label} | {name:<24} success {s['success']:.1%}  false {s['false_resolution']:.1%}  "
            f"bad-esc {s['unnecessary_escalation']:.1%}  timeout {s['timeout']:.1%}  "
            f"{s['minutes']:.0f} min  {s['steps']:.1f} steps"
        )

    record("oracle", [run_episode(c, Oracle())[0] for c in test])
    record("runbook", [run_episode(c, Runbook())[0] for c in test])
    makers = (("tree", None), ("neural", lambda: NeuralModel(hidden)))
    for name, make in makers:
        model, data = train(
            scripted, rounds, quiet=True, hidden=hidden, make_model=make, choose=pl.lookahead(seed=seed, **GATHER)
        )
        out[f"{name}_transitions"] = int(len(data["action"]))
        record(f"{name}, prior only", pl.run_agent(test, model, pl.follow_prior, batch=64))
        for depth in (1, 3, 4):
            record(f"{name}, {depth} steps", pl.run_agent(test, model, pl.lookahead(depth, prior_k=PRIOR_K), batch=64))
        for depth in (3, 4):
            choose = pl.lookahead(depth, prior_k=PRIOR_K, margin=MARGIN)
            record(f"{name}, {depth} steps, margin", pl.run_agent(test, model, choose, batch=64))
    ok = out["per_case_success"]
    out["paired"] = {
        f"{a} minus {b}": paired(ok[a], ok[b])
        for a, b in (
            ("tree, 4 steps", "runbook"),
            ("neural, 4 steps", "runbook"),
            ("tree, 4 steps", "neural, 4 steps"),
            ("tree, 4 steps", "tree, 3 steps"),
            ("tree, 3 steps", "tree, 1 steps"),
            ("tree, 3 steps", "tree, prior only"),
            ("neural, 4 steps", "neural, 3 steps"),
            ("neural, 3 steps", "neural, 1 steps"),
            ("neural, 3 steps", "neural, prior only"),
            ("tree, 4 steps, margin", "tree, 4 steps"),
            ("neural, 4 steps, margin", "neural, 4 steps"),
            ("tree, 4 steps, margin", "neural, 4 steps, margin"),
        )
    }
    for k, v in out["paired"].items():
        log(f"    {k}: {v['difference']:+.1%} ± {v['standard_error']:.1%}")
    return out


def main(path, group):
    results = []
    for label, seed, knobs in GROUPS[group]:
        results.append(run_world(label, seed, knobs))
        with open(path, "w") as f:
            json.dump(results, f)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
