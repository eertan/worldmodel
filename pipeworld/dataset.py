"""Collect transitions for training the outcome model.

Trajectories come from the scripted policies with random actions mixed in, so
every action is seen in many situations. Hidden state is never recorded. The
two "what if I stopped here" labels come from cloning the episode and actually
closing or escalating it, which a resettable environment allows.
"""

import random

import numpy as np

from . import belief as bf
from .domain import Act
from .episode import Episode, verify
from .policies import DiagnoseAll, RandomPolicy, RerunFirst, Runbook

# (policy factory, chance of substituting a random action, share of cases, counts toward value targets)
MIX = (
    (Runbook, 0.25, 0.40, True),
    (DiagnoseAll, 0.25, 0.25, True),
    (RerunFirst, 0.25, 0.10, True),
    (RandomPolicy, 0.0, 0.25, False),
)


def _stop_labels(ep):
    labels = []
    for action, good in ((Act.CLOSE_CASE, "resolved"), (Act.ESCALATE, "escalated_ok")):
        probe = ep.clone()
        probe.step(action)
        labels.append(verify(probe).status == good)
    return labels


def collect(cases, seed=0, mix=MIX, privileged=False):
    rng = random.Random(seed)
    cols = {k: [] for k in ("B", "action", "planned", "result", "minutes", "close_ok", "esc_ok", "ret", "episode", "on_policy")}
    weights = [m[2] for m in mix]
    for i, case in enumerate(cases):
        make, eps, _, on_policy = rng.choices(mix, weights)[0]
        policy = make()
        ep = Episode(case)
        ctx = ep.reset()
        b = bf.initial(ctx, case.habits if privileged else ())
        pending = policy.start(ctx)
        first = len(cols["B"])
        while not ep.done:
            substitute = eps and rng.random() < eps
            action = rng.choice(bf.WORKING) if substitute else pending
            close_ok, esc_ok = _stop_labels(ep)
            before = ep.clock
            result = ep.step(action)
            r = bf.RESULT_INDEX[action][result]
            cols["B"].append(b.copy())
            cols["action"].append(int(action))
            cols["planned"].append(int(pending))
            cols["result"].append(r)
            cols["minutes"].append(ep.clock - before)
            cols["close_ok"].append(close_ok)
            cols["esc_ok"].append(esc_ok)
            cols["episode"].append(i)
            cols["on_policy"].append(on_policy)
            bf.advance(b[None, :], action, r, ep.clock - before)
            if not substitute and not ep.done:
                pending = policy.act(result)
        ret = bf.utility(verify(ep), case.deadline)
        cols["ret"].extend([ret] * (len(cols["B"]) - first))
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["B"] = np.asarray(cols["B"], dtype=np.float32)
    return out


def collect_agent(cases, model, choose, eps=0.2, seed=0, batch=64, privileged=False):
    """Same record as `collect`, but the actions come from a model-based agent,
    with a random action substituted with probability `eps`. Adding the agent's
    own play to the training data covers the situations it actually reaches."""
    rng = random.Random(seed)
    cols = {k: [] for k in ("B", "action", "planned", "result", "minutes", "close_ok", "esc_ok", "ret", "episode", "on_policy")}
    for lo in range(0, len(cases), batch):
        live, rows_of = {}, {}
        for i in range(lo, min(lo + batch, len(cases))):
            ep = Episode(cases[i])
            live[i] = (ep, bf.initial(ep.reset(), cases[i].habits if privileged else ()))
            rows_of[i] = []
        while live:
            idx = list(live)
            chosen = choose(model, np.stack([live[i][1] for i in idx]), cases[idx[0]].deadline)
            for i, a in zip(idx, chosen):
                ep, b = live[i]
                action = rng.choice(bf.WORKING) if rng.random() < eps else Act(int(a))
                close_ok, esc_ok = _stop_labels(ep)
                before = ep.clock
                result = ep.step(action)
                r = bf.RESULT_INDEX[action][result]
                rows_of[i].append(len(cols["B"]))
                cols["B"].append(b.copy())
                cols["action"].append(int(action))
                cols["planned"].append(int(a))
                cols["result"].append(r)
                cols["minutes"].append(ep.clock - before)
                cols["close_ok"].append(close_ok)
                cols["esc_ok"].append(esc_ok)
                cols["episode"].append(i)
                cols["on_policy"].append(True)
                cols["ret"].append(0.0)
                bf.advance(b[None, :], action, r, ep.clock - before)
                if ep.done:
                    ret = bf.utility(verify(ep), cases[i].deadline)
                    for row in rows_of[i]:
                        cols["ret"][row] = ret
                    del live[i]
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["B"] = np.asarray(cols["B"], dtype=np.float32)
    return out


def merge(*datasets):
    """Concatenate datasets, renumbering episodes so they stay distinct."""
    out = {k: np.concatenate([d[k] for d in datasets]) for k in datasets[0]}
    episodes, offset = [], 0
    for d in datasets:
        episodes.append(d["episode"] + offset)
        offset += int(d["episode"].max()) + 1
    out["episode"] = np.concatenate(episodes)
    return out
