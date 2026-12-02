"""Phase 2 experiment: fit the tree outcome model, then compare action selection
with no look-ahead, one step of look-ahead, and deeper branching search.

    python -m pipeworld.phase2 [results.json]

Cases are split by time: the model trains on the first part of the stream and
is tested on cases that come after it.
"""

import json
import sys
import time

import numpy as np

from . import belief as bf
from . import planner as pl
from .dataset import collect, collect_agent, merge
from .domain import Act
from .model import OutcomeModel
from .policies import DiagnoseAll, Oracle, Runbook, run_episode
from .world import World

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def summarise(outcomes):
    n = len(outcomes)
    share = lambda s: sum(o.status == s for o in outcomes) / n
    return {
        "success": sum(o.success for o in outcomes) / n,
        "false_resolution": share("false_resolution"),
        "unnecessary_escalation": share("escalated_unnecessary"),
        "timeout": share("timeout"),
        "minutes": float(np.mean([o.minutes for o in outcomes])),
        "steps": float(np.mean([o.steps for o in outcomes])),
        "wasted_repairs": float(np.mean([o.unnecessary + o.harmful for o in outcomes])),
        "n": n,
    }


def show(name, s):
    log(
        f"{name:<22} success {s['success']:.1%}  false {s['false_resolution']:.1%}  "
        f"bad-esc {s['unnecessary_escalation']:.1%}  timeout {s['timeout']:.1%}  "
        f"{s['minutes']:.0f} min  {s['steps']:.1f} steps  (n={s['n']})"
    )


def result_log_loss(model, data):
    """Held-out log loss of the result prediction per action, against always
    predicting that action's overall result frequencies."""
    out = {}
    for a in bf.WORKING:
        if len(bf.RESULTS[a]) == 1:
            continue
        rows = np.flatnonzero(data["action"] == a)
        if len(rows) < 50:
            continue
        y = data["result"][rows]
        P = np.clip(model.result_proba(a, data["B"][rows]), 1e-6, 1)
        prior = np.clip(model.result_prior[a], 1e-6, 1)
        out[a.name.lower()] = {
            "model": float(-np.log(P[np.arange(len(rows)), y]).mean()),
            "frequencies_only": float(-np.log(prior[y]).mean()),
            "n": int(len(rows)),
        }
    return out


def calibration(p, y, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            rows.append({"predicted": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return rows


def rollout_depth_curve(model, data, horizons=(1, 2, 3, 4, 5), starts=2500, samples=16, seed=0):
    """How well the model predicts a result k steps ahead when it must imagine
    the k-1 results in between instead of seeing them."""
    rng = np.random.default_rng(seed)
    ep, action, result, B = data["episode"], data["action"], data["result"], data["B"]
    multi = np.array([len(bf.RESULTS[Act(a)]) > 1 and Act(a) in bf.WORKING for a in range(bf.N_ACT)])
    curve = {}
    for k in horizons:
        last = np.arange(len(ep) - k + 1) + k - 1
        ok = (ep[: len(last)] == ep[last]) & multi[action[last]] & np.isin(action[last - (k - 1)], bf.WORKING)
        for j in range(k - 1):
            ok &= np.isin(action[np.arange(len(last)) + j], bf.WORKING)
        t = np.flatnonzero(ok)
        t = rng.choice(t, min(starts, len(t)), replace=False)
        sim = np.repeat(B[t], samples, axis=0)
        for j in range(k - 1):
            acts = np.repeat(action[t + j], samples)
            for a in np.unique(acts):
                rows = np.flatnonzero(acts == a)
                P = model.result_proba(Act(a), sim[rows])
                drawn = (rng.random((len(rows), 1)) > P.cumsum(axis=1)).sum(axis=1).clip(0, P.shape[1] - 1)
                for r in np.unique(drawn):
                    sub = rows[drawn == r]
                    block = sim[sub]
                    bf.advance(block, Act(a), int(r), model.minutes(Act(a), int(r), block))
                    sim[sub] = block
        final, truth = action[t + k - 1], result[t + k - 1]
        nll, base = np.zeros(len(t)), np.zeros(len(t))
        for a in np.unique(final):
            sel = np.flatnonzero(final == a)
            rows = (sel[:, None] * samples + np.arange(samples)).ravel()
            P = model.result_proba(Act(a), sim[rows]).reshape(len(sel), samples, -1).mean(axis=1)
            nll[sel] = -np.log(np.clip(P[np.arange(len(sel)), truth[sel]], 1e-6, 1))
            base[sel] = -np.log(np.clip(model.result_prior[Act(a)][truth[sel]], 1e-6, 1))
        curve[k] = {"model": float(nll.mean()), "frequencies_only": float(base.mean()), "n": int(len(t))}
    return curve


def pass_k(cases, play, k=4):
    """Share of cases solved on every one of k independent trials."""
    wins = np.ones(len(cases), dtype=bool)
    single = []
    for trial in range(k):
        outs = play(cases, trial)
        ok = np.array([o.success for o in outs])
        single.append(ok.mean())
        wins &= ok
    return {"pass_1": float(np.mean(single)), f"pass_{k}": float(wins.mean()), "n": len(cases)}


def reanalyse(data, model, deadline, depth=2, prior_k=3, explore=3, blend=1.0, seed=0, chunk=8192):
    """Relabel the value and prior targets by search with `model`.

    The recorded targets depend on who was playing: `ret` is how that agent's
    case ended and `planned` is what it chose. Here every stored situation gets
    instead the value search assigns to carrying on (the best working action)
    and the action search would choose. The recorded facts (results, minutes,
    whether closing or escalating was right) are untouched. Every row becomes
    usable for the value and prior, including rows from the random policy.
    `blend` below 1 mixes the search value with the recorded return where the
    recorded return was on-policy."""
    rng = np.random.default_rng(seed)
    out = dict(data)
    n = len(data["action"])
    value, planned = np.empty(n, dtype=np.float32), np.empty(n, dtype=data["planned"].dtype)
    for lo in range(0, n, chunk):
        B = data["B"][lo : lo + chunk]
        Q = pl.q_values(model, model.start(B), depth, deadline, None, prior_k, explore, rng)
        # no outcome is worth more than a resolved case or less than a false resolution at the deadline
        value[lo : lo + chunk] = np.clip(Q[:, bf.WORKING].max(axis=1), bf.U_FALSE_RESOLUTION - bf.TIME_WEIGHT, bf.U_RESOLVED)
        planned[lo : lo + chunk] = Q.argmax(axis=1)
    on = data["on_policy"].astype(bool)
    out["ret"] = np.where(on, blend * value + (1 - blend) * data["ret"], value).astype(data["ret"].dtype)
    out["planned"] = planned
    out["on_policy"] = np.ones_like(data["on_policy"])
    return out


def train(scripted, agent_rounds, probe=None, rounds_log=None, quiet=False, privileged=False, hidden=(), make_model=None, choose=None, relabel=None):
    """Fit on scripted play, then repeatedly add the agent's own play and refit.

    With `relabel` (keyword arguments for `reanalyse`), each refit after the
    first uses value and prior targets relabelled by search with the previous
    model, instead of the recorded outcomes and choices."""
    say = (lambda *a: None) if quiet else log
    make_model = make_model or (lambda: OutcomeModel(hidden))
    choose = choose or pl.lookahead(1)  # the agent whose own play is added each round
    data = collect(scripted, privileged=privileged)
    model = make_model().fit(data)
    say(f"round 0: {len(data['action']):,} transitions from scripted policies")
    for i, cases in enumerate(agent_rounds, 1):
        if probe is not None:
            s = summarise(pl.run_agent(probe, model, pl.lookahead(1)))
            if rounds_log is not None:
                rounds_log.append({"round": i - 1, "transitions": int(len(data["action"])), "lookahead_1_success": s["success"]})
            say(f"  one-step look-ahead after round {i - 1}: success {s['success']:.1%}")
        data = merge(data, collect_agent(cases, model, choose, eps=0.2, seed=i, batch=256, privileged=privileged))
        fit_on = reanalyse(data, model, cases[0].deadline, seed=i, **relabel) if relabel is not None else data
        model = make_model().fit(fit_on)
        say(f"round {i}: {len(data['action']):,} transitions after adding the agent's own play")
    return model, data


def main(path=None):
    world = World(seed=7)
    scripted = world.cases(12000)
    agent_rounds = [world.cases(6000) for _ in range(3)]
    held_out = world.cases(3000)
    test = world.cases(1500)
    res = {"policies": {}, "rounds": []}

    model, _ = train(scripted, agent_rounds, probe=test[:400], rounds_log=res["rounds"])

    held = collect(held_out, seed=99)
    res["result_log_loss"] = result_log_loss(model, held)
    res["close_calibration"] = calibration(model.p_close_ok(held["B"]), held["close_ok"])
    res["rollout_depth"] = rollout_depth_curve(model, held)
    log("result prediction, held-out log loss (model vs frequencies only):")
    for name, v in res["result_log_loss"].items():
        log(f"  {name:<22} {v['model']:.3f} vs {v['frequencies_only']:.3f}")
    log("'would closing now be correct?' calibration:", [(round(r["predicted"], 2), round(r["observed"], 2)) for r in res["close_calibration"]])
    log("k-step-ahead result prediction (model vs frequencies only):")
    for k, v in res["rollout_depth"].items():
        log(f"  k={k}: {v['model']:.3f} vs {v['frequencies_only']:.3f}  (n={v['n']})")

    for name, make in (("oracle", Oracle), ("runbook", Runbook), ("diagnose_all", DiagnoseAll)):
        res["policies"][name] = summarise([run_episode(c, make())[0] for c in test])
        show(name, res["policies"][name])
    for name, choose, cases in (
        ("direct (no model)", pl.direct, test),
        ("look-ahead 1", pl.lookahead(1), test),
        ("look-ahead 2", pl.lookahead(2), test),
        ("look-ahead 3", pl.lookahead(3), test[:150]),
    ):
        res["policies"][name] = summarise(pl.run_agent(cases, model, choose))
        show(name, res["policies"][name])
    res["policies"]["look-ahead 2 (first 150)"] = summarise(pl.run_agent(test[:150], model, pl.lookahead(2)))
    show("look-ahead 2 (first 150)", res["policies"]["look-ahead 2 (first 150)"])

    sub = test[:400]
    res["repeatability"] = {
        "runbook": pass_k(sub, lambda cs, t: [run_episode(c, Runbook(), t)[0] for c in cs]),
        "look-ahead 2": pass_k(sub, lambda cs, t: pl.run_agent(cs, model, pl.lookahead(2), trial=t)),
    }
    log("repeatability:", res["repeatability"])
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        log("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
