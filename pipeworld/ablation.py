"""What is knowing the source, and the calendar context, worth?

    python -m pipeworld.ablation results/ablation.json

In each world, three models are fitted on identical training data: the full
model, one that cannot see which source a case is for, and one that also
cannot see the calendar context. The drop from the first to the last is the
most that source- and context-specific memory could recover.
"""

import json
import sys

import numpy as np

from . import belief as bf
from . import planner as pl
from .dataset import collect
from .model import OutcomeModel
from .phase2 import log, result_log_loss, summarise, train
from .robustness import paired
from .world import Knobs, World

WORLDS = (
    ("default, seed 7", 7, Knobs()),
    ("many recurring exceptions", 7, Knobs(quirk_rate=0.8)),
)
VARIANTS = (
    ("full", ()),
    ("no source", (bf.SOURCE, bf.KIND)),
    ("no source, no calendar context", (bf.SOURCE, bf.KIND, bf.WEEKDAY, bf.MONTH_END, bf.POST_HOLIDAY)),
)


def main(path):
    results = []
    for label, seed, knobs in WORLDS:
        world = World(seed=seed, knobs=knobs)
        scripted = world.cases(12000)
        rounds = [world.cases(6000) for _ in range(3)]
        held = collect(world.cases(3000), seed=99)
        test = world.cases(1000)
        _, data = train(scripted, rounds, quiet=True)
        out = {"label": label, "variants": {}, "per_case_success": {}}
        for name, hidden in VARIANTS:
            model = OutcomeModel(hidden_features=hidden).fit(data)
            ll = result_log_loss(model, held)
            n = sum(v["n"] for v in ll.values())
            outcomes = pl.run_agent(test, model, pl.lookahead(3, 6), batch=64)
            out["variants"][name] = {
                "result_log_loss": sum(v["model"] * v["n"] for v in ll.values()) / n,
                "result_log_loss_by_action": {k: v["model"] for k, v in ll.items()},
                **summarise(outcomes),
            }
            out["per_case_success"][name] = [int(o.success) for o in outcomes]
            v = out["variants"][name]
            log(f"{label} | {name:<32} success {v['success']:.1%}  log loss {v['result_log_loss']:.4f}  {v['minutes']:.0f} min")
        ok = out["per_case_success"]
        out["paired"] = {f"full minus {name}": paired(ok["full"], ok[name]) for name, _ in VARIANTS[1:]}
        for k, v in out["paired"].items():
            log(f"    {k}: {v['difference']:+.1%} ± {v['standard_error']:.1%}")
        results.append(out)
        with open(path, "w") as f:
            json.dump(results, f)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
