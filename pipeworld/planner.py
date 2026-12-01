"""Branching look-ahead over the outcome model.

For every belief the planner considers every action, branches on each result
the model thinks possible, updates the imagined belief, and repeats to the
given depth. Where the search ends it uses the model's estimate of the value
of carrying on. It then takes one real action, sees the real result, and
plans again.
"""

import numpy as np

from . import belief as bf
from .domain import Act
from .episode import Episode, verify

MIN_BRANCH_PROB = 0.02


def stop_values(model, B, deadline):
    time_cost = bf.TIME_WEIGHT * np.minimum(B[:, bf.CLOCK], deadline) / deadline
    pc, pe = model.p_close_ok(B), model.p_escalate_ok(B)
    close = pc * bf.U_RESOLVED + (1 - pc) * bf.U_FALSE_RESOLUTION - time_cost
    escalate = pe * bf.U_ESCALATED_OK + (1 - pe) * bf.U_ESCALATED_UNNECESSARY - time_cost
    return close, escalate


def q_values(model, B, depth, deadline):
    """Expected utility of each action from each belief, shape (n, n_actions)."""
    n = len(B)
    Q = np.zeros((n, bf.N_ACT))
    Q[:, Act.CLOSE_CASE], Q[:, Act.ESCALATE] = stop_values(model, B, deadline)

    children, owners = [], []  # imagined next beliefs, and (action, row indices, probabilities)
    for a in bf.WORKING:
        P = model.result_proba(a, B)
        P = np.where(P < MIN_BRANCH_PROB, 0.0, P)
        P /= P.sum(axis=1, keepdims=True)
        for r in range(P.shape[1]):
            rows = np.flatnonzero(P[:, r])
            if len(rows) == 0:
                continue
            nxt = B[rows].copy()
            bf.advance(nxt, a, r, model.minutes(a, r, nxt))
            children.append(nxt)
            owners.append((a, rows, P[rows, r]))

    C = np.concatenate(children)
    if depth <= 1:
        V = np.maximum(model.value(C), np.maximum(*stop_values(model, C, deadline)))
    else:
        V = q_values(model, C, depth - 1, deadline).max(axis=1)
    late = bf.out_of_time(C, deadline)
    V[late] = bf.U_TIMEOUT - bf.TIME_WEIGHT
    start = 0
    for (a, rows, p), child in zip(owners, children):
        np.add.at(Q[:, a], rows, p * V[start : start + len(child)])
        start += len(child)
    return Q


def lookahead(depth):
    def choose(model, B, deadline):
        return q_values(model, B, depth, deadline).argmax(axis=1)

    choose.__name__ = f"lookahead_{depth}"
    return choose


def direct(model, B, deadline):
    """Model-free baseline: pick the action with the best learned value, no search."""
    return model.q_direct(B).argmax(axis=1)


def run_agent(cases, model, choose, batch=32, trial=0):
    """Play cases with `choose(model, beliefs, deadline) -> actions`, several at a time."""
    outcomes = [None] * len(cases)
    for lo in range(0, len(cases), batch):
        live = {}
        for i in range(lo, min(lo + batch, len(cases))):
            ep = Episode(cases[i], trial)
            live[i] = (ep, bf.initial(ep.reset()))
        while live:
            idx = list(live)
            B = np.stack([live[i][1] for i in idx])
            actions = choose(model, B, cases[idx[0]].deadline)
            for i, a in zip(idx, actions):
                ep, b = live[i]
                a = Act(int(a))
                before = ep.clock
                result = ep.step(a)
                if ep.done:
                    outcomes[i] = verify(ep)
                    del live[i]
                else:
                    bf.advance(b[None, :], a, bf.RESULT_INDEX[a][result], ep.clock - before)
    return outcomes
