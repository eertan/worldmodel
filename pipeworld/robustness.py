"""Repeat the look-ahead comparison across world seeds and generator settings.

    python -m pipeworld.robustness results/robustness.json

Each world gets its own model, trained on the first 30,000 cases of that
world's stream and tested on 1,000 later ones. Per-case results are saved so
differences between policies can be tested on the same cases.
"""

import json
import sys

import numpy as np

from . import planner as pl
from .phase2 import log, summarise, train
from .policies import Oracle, Runbook, run_episode
from .world import Knobs, World

WORLDS = (
    ("default, seed 7", 7, Knobs()),
    ("default, seed 21", 21, Knobs()),
    ("default, seed 33", 33, Knobs()),
    ("3x observation noise", 7, Knobs(noise=3.0)),
    ("many recurring exceptions", 7, Knobs(quirk_rate=0.8)),
    ("drift, 1 source change per ~100 cases", 7, Knobs(drift_rate=0.01)),
    ("loose deadline, 6h", 7, Knobs(deadline=360)),
)
BEAM = 6
N_TEST = 1000


def paired(a, b):
    """Mean difference in success (a - b) on the same cases, with its standard error."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return {"difference": float(d.mean()), "standard_error": float(d.std(ddof=1) / np.sqrt(len(d)))}


def run_world(label, seed, knobs, deep_cases=0):
    world = World(seed=seed, knobs=knobs)
    scripted = world.cases(12000)
    rounds = [world.cases(6000) for _ in range(3)]
    test = world.cases(N_TEST)
    model, _ = train(scripted, rounds, quiet=True)
    runs = {
        "oracle": [run_episode(c, Oracle())[0] for c in test],
        "runbook": [run_episode(c, Runbook())[0] for c in test],
        "look-ahead 1": pl.run_agent(test, model, pl.lookahead(1), batch=128),
        "look-ahead 2": pl.run_agent(test, model, pl.lookahead(2, BEAM), batch=64),
        "look-ahead 3": pl.run_agent(test, model, pl.lookahead(3, BEAM), batch=64),
    }
    if deep_cases:
        runs["look-ahead 4 (beam 4)"] = pl.run_agent(test[:deep_cases], model, pl.lookahead(4, 4), batch=64)
    out = {"label": label, "seed": seed, "policies": {}, "per_case_success": {}}
    for name, outcomes in runs.items():
        out["policies"][name] = summarise(outcomes)
        out["per_case_success"][name] = [int(o.success) for o in outcomes]
    ok = out["per_case_success"]
    out["paired"] = {
        "look-ahead 2 minus runbook": paired(ok["look-ahead 2"], ok["runbook"]),
        "look-ahead 3 minus runbook": paired(ok["look-ahead 3"], ok["runbook"]),
        "look-ahead 2 minus look-ahead 1": paired(ok["look-ahead 2"], ok["look-ahead 1"]),
        "look-ahead 3 minus look-ahead 2": paired(ok["look-ahead 3"], ok["look-ahead 2"]),
    }
    if deep_cases:
        out["paired"]["look-ahead 4 minus look-ahead 3"] = paired(
            ok["look-ahead 4 (beam 4)"], ok["look-ahead 3"][:deep_cases]
        )
    return out


def main(path):
    results = []
    for i, (label, seed, knobs) in enumerate(WORLDS):
        r = run_world(label, seed, knobs, deep_cases=400 if i == 0 else 0)
        results.append(r)
        p = r["policies"]
        log(label + ":  " + "  ".join(f"{k} {v['success']:.1%}" for k, v in p.items()))
        for k, v in r["paired"].items():
            log(f"    {k}: {v['difference']:+.1%} ± {v['standard_error']:.1%}")
        with open(path, "w") as f:
            json.dump(results, f)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
