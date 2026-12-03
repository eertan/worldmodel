"""Model-free comparison: fitted Q iteration, no result model and no look-ahead.

    python -m pipeworld.modelfree results/modelfree_default.json default
    python -m pipeworld.modelfree results/modelfree_hard.json hard

The agent learns the value of every action directly from the same recorded
transitions the world model is trained on, and acts by taking the action with
the highest value. It never predicts what an action will return.

Values of working actions are learned by fitted Q iteration: the target for
(belief, action) is the best value available from the belief that actually
followed, under the previous iteration's estimate, or the real outcome where
the case ended there. Values of closing and escalating come from the same
"would stopping now be right" labels the world model uses. Its own play is
added over the same rounds as for the world model.
"""

import json
import sys

import numpy as np

from . import belief as bf
from . import planner as pl
from .domain import Act
from .model import OutcomeModel, _train
from .phase2 import log, summarise, train
from .robustness import paired
from .sweep import GATHER, GROUPS, MARGIN, N_TEST, PRIOR_K
from .world import World

_WORKING = np.array([int(a) for a in bf.WORKING])
BLEND = 0.8  # chosen on 500 tuning cases of the default world, seed 7; see docs/PROGRESS.md


def next_row(episode):
    """Index of the row that follows each row in its episode, -1 for the last."""
    order = np.argsort(episode, kind="stable")
    nxt = np.full(len(episode), -1)
    same = episode[order[1:]] == episode[order[:-1]]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


class FittedQ:
    def __init__(self, deadline, iterations=6, blend=1.0, support_k=None, hidden_features=()):
        """`blend` below 1 mixes each bootstrapped target with the recorded
        outcome of that case. `iterations=0` is plain regression on outcomes.
        With `support_k`, the best next value is taken only over the `support_k`
        working actions that the recorded agents most often intended in that
        situation, so the target cannot rest on actions the data barely covers."""
        self.deadline, self.iterations, self.blend, self.support_k = deadline, iterations, blend, support_k
        self.hidden = list(hidden_features)

    def _see(self, B):
        if not self.hidden:
            return B
        B = B.copy()
        B[:, self.hidden] = 0
        return B

    def fit(self, data):
        B, action, ret = self._see(data["B"]), data["action"], data["ret"].astype(np.float64)
        self.close_model = _train(B, data["close_ok"].astype(int), "binary")
        self.esc_model = _train(B, data["esc_ok"].astype(int), "binary")
        rows = np.flatnonzero(np.isin(action, _WORKING))
        nxt = next_row(data["episode"])[rows]
        ended = nxt < 0  # ran out of time or steps on this action: the outcome is the target
        X = np.column_stack([B[rows], action[rows]])
        fit = lambda y: _train(X, y, "regression", extra_categorical=[B.shape[1]])
        self.q_model = fit(ret[rows])
        after = B[nxt[~ended]]
        stop_after = np.maximum(*pl.stop_values(self, after, self.deadline))
        barred = 0.0
        if self.support_k and self.iterations:
            on = data["on_policy"].astype(bool)
            intended = _train(B[on], data["planned"][on], "multiclass", bf.N_ACT).predict(after)[:, _WORKING]
            cutoff = np.partition(intended, -self.support_k, axis=1)[:, -self.support_k]
            barred = np.where(intended >= cutoff[:, None], 0.0, -np.inf)
        for _ in range(self.iterations):
            target = ret[rows].copy()
            best = np.maximum(stop_after, (self._working(after) + barred).max(axis=1))
            target[~ended] = self.blend * best + (1 - self.blend) * target[~ended]
            self.q_model = fit(target)
        return self

    def _working(self, B, chunk=20000):
        out = np.empty((len(B), len(_WORKING)))
        for lo in range(0, len(B), chunk):
            b = B[lo : lo + chunk]
            X = np.column_stack([np.repeat(b, len(_WORKING), axis=0), np.tile(_WORKING, len(b))])
            out[lo : lo + chunk] = self.q_model.predict(X).reshape(len(b), len(_WORKING))
        return out

    # the parts of the planner's model interface that stopping needs

    def start(self, B):
        return B

    def clock(self, S):
        return S[:, bf.CLOCK]

    def p_close_ok(self, B):
        return self.close_model.predict(self._see(B))

    def p_escalate_ok(self, B):
        return self.esc_model.predict(self._see(B))

    def q_direct(self, B):
        """Action values, shape (n, n_actions)."""
        Q = np.empty((len(B), bf.N_ACT))
        Q[:, Act.CLOSE_CASE], Q[:, Act.ESCALATE] = pl.stop_values(self, B, self.deadline)
        Q[:, _WORKING] = self._working(self._see(B))
        return Q


def greedy(margin=0.0):
    """Take the action with the highest learned value; `margin` as in `planner.lookahead`."""

    def choose(model, B, deadline):
        Q = model.q_direct(model.start(B))
        if margin:
            Q[:, bf.WORKING] -= margin
        return Q.argmax(axis=1)

    return choose


def run_world(label, seed, knobs):
    world = World(seed=seed, knobs=knobs)
    scripted = world.cases(12000)
    rounds = [world.cases(6000) for _ in range(3)]
    test = world.cases(N_TEST)
    deadline = test[0].deadline
    hidden = (bf.SOURCE, bf.KIND) if knobs.n_sources > 20 else ()
    out = {"label": label, "seed": seed, "policies": {}, "per_case_success": {}}

    def record(name, outcomes):
        s = summarise(outcomes)
        out["policies"][name] = s
        out["per_case_success"][name] = [int(o.success) for o in outcomes]
        log(
            f"{label} | {name:<34} success {s['success']:.1%}  false {s['false_resolution']:.1%}  "
            f"bad-esc {s['unnecessary_escalation']:.1%}  timeout {s['timeout']:.1%}  "
            f"{s['minutes']:.0f} min  {s['steps']:.1f} steps"
        )

    make = lambda: FittedQ(deadline, blend=BLEND, hidden_features=hidden)
    own, _ = train(scripted, rounds, quiet=True, make_model=make, choose=greedy())
    record("model-free, own play", pl.run_agent(test, own, greedy(), batch=64))
    record("model-free, own play, margin", pl.run_agent(test, own, greedy(MARGIN), batch=64))

    tree, data = train(scripted, rounds, quiet=True, hidden=hidden, choose=pl.lookahead(seed=seed, **GATHER))
    record("tree, prior only", pl.run_agent(test, tree, pl.follow_prior, batch=64))
    record("tree, 4 steps, margin", pl.run_agent(test, tree, pl.lookahead(4, prior_k=PRIOR_K, margin=MARGIN), batch=64))

    borrowed = make().fit(data)
    record("model-free, tree agent's data", pl.run_agent(test, borrowed, greedy(MARGIN), batch=64))

    ok = out["per_case_success"]
    best = max(("model-free, own play", "model-free, own play, margin", "model-free, tree agent's data"), key=lambda k: np.mean(ok[k]))
    out["paired"] = {
        f"tree, 4 steps, margin minus {k}": paired(ok["tree, 4 steps, margin"], ok[k])
        for k in ("model-free, own play, margin", "model-free, tree agent's data", "tree, prior only")
    }
    out["best_model_free"] = best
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
