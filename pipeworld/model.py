"""Tree-based outcome model: the first, simplest world model.

For a belief and an action it predicts the distribution over what the action
returns and how long it takes. Because the belief update is a fixed function
of (belief, action, result, minutes), these predictions compose: a predicted
belief can be fed straight back in, which is what lets a planner look ahead.

It also predicts what stopping now would yield (close or escalate), and the
value of carrying on the way the data-collecting policies did, which the
planner uses where its search ends.
"""

import lightgbm as lgb
import numpy as np

from . import belief as bf
from .domain import MINUTES, Act

PARAMS = dict(
    learning_rate=0.08, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.9,
    lambda_l2=1.0, verbose=-1, num_threads=4, max_cat_to_onehot=16,
)
ROUNDS = 160


def _train(X, y, objective, num_class=None, extra_categorical=()):
    params = dict(PARAMS, objective=objective)
    if num_class:
        params["num_class"] = num_class
    data = lgb.Dataset(X, label=y, categorical_feature=bf.CATEGORICAL + list(extra_categorical), free_raw_data=False)
    return lgb.train(params, data, num_boost_round=ROUNDS)


def fit_minutes(B, action, result, minutes, n_sources):
    """Mean duration by (action, result, source); falls back to the action's mean."""
    tables = {}
    source = B[:, bf.SOURCE].astype(int)
    for a in bf.WORKING:
        k = len(bf.RESULTS[a])
        table = np.full((k, n_sources), float(MINUTES.get(a, 0)))
        rows = action == a
        if a in (Act.RERUN_JOB, Act.REQUEST_RESEND) and rows.any():
            table[:] = minutes[rows].mean()
            for r in range(k):
                for s in range(n_sources):
                    m = rows & (result == r) & (source == s)
                    if m.sum() >= 5:
                        table[r, s] = minutes[m].mean()
        tables[a] = table
    return tables


class OutcomeModel:
    def __init__(self, hidden_features=()):
        """`hidden_features` are belief columns the model is not allowed to see,
        for measuring what that information is worth."""
        self.hidden = list(hidden_features)

    def _see(self, B):
        if not self.hidden:
            return B
        B = B.copy()
        B[:, self.hidden] = 0
        return B

    def fit(self, data):
        B, action, result = self._see(data["B"]), data["action"], data["result"]
        self.n_sources = int(data["B"][:, bf.SOURCE].max()) + 1
        self.result_models, self.result_prior = {}, {}
        for a in bf.WORKING:
            k = len(bf.RESULTS[a])
            rows = action == a
            counts = np.bincount(result[rows], minlength=k) + 0.5
            self.result_prior[a] = counts / counts.sum()
            if k == 1:
                continue
            present = np.flatnonzero(np.bincount(result[rows], minlength=k))
            remap = np.full(k, -1)
            remap[present] = np.arange(len(present))
            y = remap[result[rows]]
            if len(present) == 1:
                self.result_models[a] = (None, present)
            elif len(present) == 2:
                self.result_models[a] = (_train(B[rows], y, "binary"), present)
            else:
                self.result_models[a] = (_train(B[rows], y, "multiclass", len(present)), present)
        self.close_model = _train(B, data["close_ok"].astype(int), "binary")
        self.esc_model = _train(B, data["esc_ok"].astype(int), "binary")
        on = data["on_policy"]
        self.value_model = _train(B[on], data["ret"][on], "regression")
        # Model-free comparison: value of taking an action and then following the data policies.
        XA = np.column_stack([B[on], action[on]])
        self.q_model = _train(XA, data["ret"][on], "regression", extra_categorical=[B.shape[1]])
        self.minutes_table = fit_minutes(B, action, result, data["minutes"], self.n_sources)
        # Which action a competent agent intends from each belief.
        self.prior_model = _train(B[on], data["planned"][on], "multiclass", bf.N_ACT)
        return self

    def prior(self, B):
        return self.prior_model.predict(self._see(B))

    # For the tree model a planning state is simply the typed belief.

    def start(self, B):
        return B

    def step(self, S, a, r):
        nxt = S.copy()
        return bf.advance(nxt, a, r, self.minutes(a, r, nxt))

    def clock(self, S):
        return S[:, bf.CLOCK]

    def steps(self, S):
        return S[:, bf.STEPS]

    def result_proba(self, a, B):
        k = len(bf.RESULTS[a])
        if k == 1:
            return np.ones((len(B), 1))
        B = self._see(B)
        model, present = self.result_models[a]
        P = np.zeros((len(B), k))
        if model is None:
            P[:, present[0]] = 1.0
        elif len(present) == 2:
            p1 = model.predict(B)
            P[:, present[0]], P[:, present[1]] = 1.0 - p1, p1
        else:
            P[:, present] = model.predict(B)
        return P

    def minutes(self, a, r, B):
        return self.minutes_table[a][r, self._see(B)[:, bf.SOURCE].astype(int)]

    def p_close_ok(self, B):
        return self.close_model.predict(self._see(B))

    def p_escalate_ok(self, B):
        return self.esc_model.predict(self._see(B))

    def value(self, B):
        return self.value_model.predict(self._see(B))

    def q_direct(self, B):
        """Model-free action values, shape (n, n_actions)."""
        n = len(B)
        B = self._see(B)
        X = np.column_stack([np.repeat(B, bf.N_ACT, axis=0), np.tile(np.arange(bf.N_ACT), n)])
        return self.q_model.predict(X).reshape(n, bf.N_ACT)
