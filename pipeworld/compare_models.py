"""Tree model against the neural latent model.

    python -m pipeworld.compare_models results/neural_vs_tree.json [realistic]

Part A fits both models on identical data (the tree agent's training set) and
runs both through the same prior-guided planner on the same later cases. Part B lets the
neural model gather its own training rounds, as the tree model did.
"""

import json
import sys

import numpy as np

from . import belief as bf
from . import planner as pl
from .dataset import collect
from .domain import Act
from .model import OutcomeModel
from .neural import NeuralModel
from .phase2 import calibration, log, result_log_loss, rollout_depth_curve, summarise, train
from .policies import Oracle, Runbook, run_episode
from .robustness import paired
from .world import REALISTIC, Knobs, World

DEPTHS = (1, 2, 3, 4)
PRIOR_K = 3  # the search considers the 3 actions the policy prior rates most likely
# Agent used to gather each model's own training rounds. The three random extra actions per
# decision matter: without them the prior trains on its own shortlist and narrows.
GATHER = pl.lookahead(2, prior_k=PRIOR_K, explore=3)


def latent_rollout_curve(model, data, horizons=(1, 2, 3, 4, 5), starts=4000, seed=0):
    """Result log loss k steps ahead when the latent is rolled forward by the
    learned transition (given the real actions and results) instead of being
    re-encoded from the real belief. k=1 uses the encoder directly."""
    rng = np.random.default_rng(seed)
    ep, action, result, B = data["episode"], data["action"], data["result"], data["B"]
    multi = np.array([len(bf.RESULTS[Act(a)]) > 1 and Act(a) in bf.WORKING for a in range(bf.N_ACT)])
    curve = {}
    for k in horizons:
        last = np.arange(len(ep) - k + 1) + k - 1
        t = np.flatnonzero((ep[: len(last)] == ep[last]) & multi[action[last]])
        t = rng.choice(t, min(starts, len(t)), replace=False)
        S = model.start(B[t])
        for j in range(k - 1):
            a_j, r_j = action[t + j], result[t + j]
            for a in np.unique(a_j):
                for r in np.unique(r_j[a_j == a]):
                    rows = np.flatnonzero((a_j == a) & (r_j == r))
                    S[rows] = model.step(S[rows], Act(a), int(r))
        final, truth = action[t + k - 1], result[t + k - 1]
        nll, direct = np.zeros(len(t)), np.zeros(len(t))
        for a in np.unique(final):
            sel = np.flatnonzero(final == a)
            P = model.result_proba(Act(a), S[sel])
            nll[sel] = -np.log(np.clip(P[np.arange(len(sel)), truth[sel]], 1e-6, 1))
            P0 = model.result_proba(Act(a), B[t[sel] + k - 1])
            direct[sel] = -np.log(np.clip(P0[np.arange(len(sel)), truth[sel]], 1e-6, 1))
        curve[k] = {"rolled_latent": float(nll.mean()), "re_encoded": float(direct.mean()), "n": int(len(t))}
    return curve


def evaluate(name, model, test, held, out):
    ll = result_log_loss(model, held)
    n = sum(v["n"] for v in ll.values())
    entry = {
        "result_log_loss": sum(v["model"] * v["n"] for v in ll.values()) / n,
        "close_calibration": calibration(model.p_close_ok(held["B"]), held["close_ok"]),
        "imagined_rollout": rollout_depth_curve(model, held),
        "policies": {},
    }
    log(f"{name}: result log loss {entry['result_log_loss']:.4f}")
    log("   k-step forecast, imagining results in between:", {k: round(v["model"], 3) for k, v in entry["imagined_rollout"].items()})
    runs = [("prior only", pl.follow_prior)] + [(f"look-ahead {d}", pl.lookahead(d, prior_k=PRIOR_K)) for d in DEPTHS]
    for label, choose in runs:
        outcomes = pl.run_agent(test, model, choose, batch=64)
        s = summarise(outcomes)
        entry["policies"][label] = s
        out["per_case_success"][f"{name}, {label}"] = [int(o.success) for o in outcomes]
        log(
            f"   {label}: success {s['success']:.1%}  false {s['false_resolution']:.1%}  "
            f"bad-esc {s['unnecessary_escalation']:.1%}  timeout {s['timeout']:.1%}  {s['minutes']:.0f} min"
        )
    out["models"][name] = entry
    return entry


def main(path, knobs=Knobs(), seed=7):
    world = World(seed=seed, knobs=knobs)
    scripted = world.cases(12000)
    rounds = [world.cases(6000) for _ in range(3)]
    held = collect(world.cases(3000), seed=99)
    test = world.cases(1000)
    out = {"models": {}, "per_case_success": {}, "baselines": {}}
    for name, make in (("oracle", Oracle), ("runbook", Runbook)):
        out["baselines"][name] = summarise([run_episode(c, make())[0] for c in test])
        log(f"{name}: success {out['baselines'][name]['success']:.1%}")

    hidden = (bf.SOURCE, bf.KIND) if knobs.n_sources > 20 else ()  # identity hurts when habits keep changing
    tree, data = train(scripted, rounds, quiet=True, hidden=hidden, choose=GATHER)
    log(f"training data: {len(data['action']):,} transitions gathered by the tree agent")
    evaluate("tree", tree, test, held, out)
    neural = NeuralModel(hidden).fit(data, log=log)
    entry = evaluate("neural, same data", neural, test, held, out)
    entry["latent_rollout"] = latent_rollout_curve(neural, held)
    log("   k-step forecast from the rolled latent vs re-encoding the real belief:")
    for k, v in entry["latent_rollout"].items():
        log(f"      k={k}: {v['rolled_latent']:.3f} vs {v['re_encoded']:.3f}")
    with open(path, "w") as f:
        json.dump(out, f)

    own, own_data = train(scripted, rounds, quiet=True, make_model=lambda: NeuralModel(hidden), choose=GATHER)
    log(f"neural agent's own training data: {len(own_data['action']):,} transitions")
    evaluate("neural, own data", own, test, held, out)

    ok = out["per_case_success"]
    out["paired"] = {
        f"{a} minus {b}": paired(ok[a], ok[b])
        for a, b in (
            ("neural, same data, look-ahead 3", "tree, look-ahead 3"),
            ("neural, own data, look-ahead 3", "tree, look-ahead 3"),
            ("neural, own data, look-ahead 3", "neural, own data, prior only"),
            ("neural, own data, look-ahead 3", "neural, own data, look-ahead 1"),
            ("neural, own data, look-ahead 4", "neural, own data, look-ahead 3"),
            ("tree, look-ahead 3", "tree, prior only"),
            ("tree, look-ahead 3", "tree, look-ahead 1"),
            ("tree, look-ahead 4", "tree, look-ahead 3"),
        )
    }
    for k, v in out["paired"].items():
        log(f"{k}: {v['difference']:+.1%} ± {v['standard_error']:.1%}")
    with open(path, "w") as f:
        json.dump(out, f)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1], REALISTIC if len(sys.argv) > 2 and sys.argv[2] == "realistic" else Knobs())
