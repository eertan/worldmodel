"""Branching look-ahead over the outcome model.

For every belief the planner considers every action, branches on each result
the model thinks possible, updates the imagined belief, and repeats to the
given depth. Where the search ends it uses the model's estimate of the value
of carrying on. It then takes one real action, sees the real result, and
plans again.
"""

import numpy as np

from . import belief as bf
from .domain import DIAGNOSTICS, MAX_STEPS, Act
from .episode import Episode, verify

MIN_BRANCH_PROB = 0.02
CERTAIN = 0.95  # set to None to let the planner take checks it can already predict
DOMINATED = -9.0


def stop_values(model, B, deadline):
    time_cost = bf.TIME_WEIGHT * np.minimum(model.clock(B), deadline) / deadline
    pc, pe = model.p_close_ok(B), model.p_escalate_ok(B)
    close = pc * bf.U_RESOLVED + (1 - pc) * bf.U_FALSE_RESOLUTION - time_cost
    escalate = pe * bf.U_ESCALATED_OK + (1 - pe) * bf.U_ESCALATED_UNNECESSARY - time_cost
    return close, escalate


LEAF_CHECKS_STOPPING = True


def leaf_value(model, C, deadline):
    """Value where the search ends: carry on as the data policies did, or stop now."""
    if not LEAF_CHECKS_STOPPING:
        return model.value(C)
    return np.maximum(model.value(C), np.maximum(*stop_values(model, C, deadline)))


def q_values(model, B, depth, deadline, beam=None, prior_k=None, explore=0, rng=None):
    """Expected utility of each action from each belief, shape (n, n_actions).

    With `prior_k`, every level considers only the `prior_k` actions the
    model's policy prior rates most likely for a competent agent, plus closing
    and escalating; all other actions are ruled out. With `beam` instead,
    levels above the last expand only the `beam` most promising actions ranked
    by a one-step look-ahead; the rest keep their one-step estimate.

    `explore` adds that many randomly chosen actions to the prior's shortlist
    at the first level only. It is for gathering training data: without it the
    prior is trained on choices made from its own shortlist and narrows."""
    n = len(B)
    keep = None
    if prior_k:
        pi = model.prior(B)
        cutoff = np.partition(pi[:, bf.WORKING], -prior_k, axis=1)[:, -prior_k]
        keep = pi >= cutoff[:, None]
        if explore:
            extra = np.asarray(bf.WORKING)[rng.random((n, len(bf.WORKING))).argsort(axis=1)[:, :explore]]
            keep[np.arange(n)[:, None], extra] = True
        Q = np.zeros((n, bf.N_ACT))
        Q[:, Act.CLOSE_CASE], Q[:, Act.ESCALATE] = stop_values(model, B, deadline)
        Q[:, bf.WORKING] = np.where(keep[:, bf.WORKING], 0.0, DOMINATED)
    elif beam and depth > 1:
        Q = q_values(model, B, 1, deadline)
        working = Q[:, bf.WORKING]
        cutoff = np.partition(working, -beam, axis=1)[:, -beam]
        keep = Q >= cutoff[:, None]
        Q[:, bf.WORKING] = np.where(keep[:, bf.WORKING], 0.0, working)
    else:
        Q = np.zeros((n, bf.N_ACT))
        Q[:, Act.CLOSE_CASE], Q[:, Act.ESCALATE] = stop_values(model, B, deadline)

    children, owners = [], []  # imagined next beliefs, and (action, row indices, probabilities)
    for a in bf.WORKING:
        active = np.arange(n) if keep is None else np.flatnonzero(keep[:, a])
        if len(active) == 0:
            continue
        P = model.result_proba(a, B[active])
        if CERTAIN and a in DIAGNOSTICS:
            # A check whose answer is already near-certain reveals nothing and, being
            # a diagnostic, changes nothing: it is dominated by not taking it.
            known = P.max(axis=1) > CERTAIN
            Q[active[known], a] = DOMINATED
            active, P = active[~known], P[~known]
            if len(active) == 0:
                continue
        P = np.where(P < MIN_BRANCH_PROB, 0.0, P)
        P /= P.sum(axis=1, keepdims=True)
        for r in range(P.shape[1]):
            hit = np.flatnonzero(P[:, r])
            if len(hit) == 0:
                continue
            rows = active[hit]
            children.append(model.step(B[rows], a, r))
            owners.append((a, rows, P[hit, r]))

    if not children:
        return Q
    C = np.concatenate(children)
    if depth <= 1:
        V = leaf_value(model, C, deadline)
    else:
        V = q_values(model, C, depth - 1, deadline, beam, prior_k).max(axis=1)
    late = (model.clock(C) > deadline) | (model.steps(C) >= MAX_STEPS)
    V[late] = bf.U_TIMEOUT - bf.TIME_WEIGHT
    start = 0
    for (a, rows, p), child in zip(owners, children):
        np.add.at(Q[:, a], rows, p * V[start : start + len(child)])
        start += len(child)
    return Q


def lookahead(depth, beam=None, prior_k=None, explore=0, seed=0, margin=0.0):
    """`margin` is how much better than stopping now a further action must look
    before it is taken. A cheap action that cannot change the outcome costs
    almost nothing under the objective, so estimation noise alone can make it
    look marginally better than closing; the margin breaks that tie."""
    rng = np.random.default_rng(seed)

    def choose(model, B, deadline):
        Q = q_values(model, model.start(B), depth, deadline, beam, prior_k, explore, rng)
        if margin:
            Q[:, bf.WORKING] -= margin
        return Q.argmax(axis=1)

    choose.__name__ = f"lookahead_{depth}" + (f"_beam{beam}" if beam else "") + (f"_prior{prior_k}" if prior_k else "")
    return choose


def follow_prior(model, B, deadline):
    """No search: take the action the policy prior rates most likely."""
    return model.prior(model.start(B)).argmax(axis=1)


def direct(model, B, deadline):
    """Model-free baseline: pick the action with the best learned value, no search."""
    return model.q_direct(model.start(B)).argmax(axis=1)


def run_agent(cases, model, choose, batch=32, trial=0, privileged=False):
    """Play cases with `choose(model, beliefs, deadline) -> actions`, several at a time."""
    outcomes = [None] * len(cases)
    for lo in range(0, len(cases), batch):
        live = {}
        for i in range(lo, min(lo + batch, len(cases))):
            ep = Episode(cases[i], trial)
            live[i] = (ep, bf.initial(ep.reset(), cases[i].habits if privileged else ()))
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
