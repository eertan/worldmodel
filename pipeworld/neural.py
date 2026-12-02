"""Neural world model with a learned latent state.

An encoder maps the typed belief to a latent vector. A transition network
moves that latent forward given an action and its result, without going back
to the typed belief. Heads read predictions off the latent: what each action
will return, whether stopping now would be right, and the value of carrying on.

Training unrolls the transition for several steps from each starting belief
and applies every prediction loss at every step, so the heads are trained on
latents the model rolled forward itself, which is what the planner uses. A
consistency term pulls each rolled latent toward the encoding of the belief
that was actually reached.

It offers the same interface as the tree model, so the planner and every
comparison work unchanged.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import belief as bf
from .domain import Act
from .model import fit_minutes

LATENT = 128
UNROLL = 5
EPOCHS = 12
BATCH = 1024

# A larger network with regularisation and early stopping: NeuralModel(**REGULARISED).
# Plans 0 to 3 points better than the defaults and takes about five times as long to fit.
REGULARISED = dict(epochs=30, patience=3, dropout=0.3, weight_decay=0.05, width=512, encoder_layers=3)

COUNT_CLIP = 10
PER_ACTION = 5  # numeric input features per action
# Final outcomes grouped by utility, for the categorical value head.
OUTCOME_UTILITY = np.array([bf.U_FALSE_RESOLUTION, bf.U_TIMEOUT, bf.U_ESCALATED_UNNECESSARY, bf.U_RESOLVED], dtype=np.float32)

N_RESULTS = np.array([len(bf.RESULTS[a]) for a in Act])
R_MAX = int(N_RESULTS.max())
LAST_OFFSET = np.concatenate([[0], np.cumsum(N_RESULTS + 1)[:-1]])  # per-action slot in the last-result table
PAIR_OFFSET = np.concatenate([[0], np.cumsum(N_RESULTS)[:-1]])  # per-action slot in the (action, result) table
_NUMERIC = [bf.KIND, bf.WEEKDAY, bf.MONTH_END, bf.POST_HOLIDAY, bf.SYMPTOM, bf.CLOCK, bf.STEPS]
_SCALE = np.array([1, 4, 1, 1, 1, 180, 30], dtype=np.float32)


class Net(nn.Module):
    def __init__(self, n_sources, n_extra, width=256, encoder_layers=1, dropout=0.0):
        super().__init__()
        self.last_emb = nn.Embedding(int((N_RESULTS + 1).sum()), 8)
        self.source_emb = nn.Embedding(n_sources, 8)
        n_in = len(_NUMERIC) + PER_ACTION * bf.N_ACT + n_extra + 8 * bf.N_ACT + 8
        body = [nn.Linear(n_in, width), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(encoder_layers - 1):
            body += [nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout)]
        self.encoder = nn.Sequential(*body, nn.Linear(width, LATENT), nn.LayerNorm(LATENT))
        self.act_emb = nn.Embedding(bf.N_ACT, 16)
        self.pair_emb = nn.Embedding(int(N_RESULTS.sum()), 16)
        self.transition = nn.Sequential(nn.Linear(LATENT + 33, width), nn.GELU(), nn.Linear(width, LATENT))
        self.norm = nn.LayerNorm(LATENT)
        self.result_head = nn.Sequential(nn.Linear(LATENT, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, bf.N_ACT * R_MAX))
        # close logit, escalate logit, value, then 4 outcome-class logits and the time cost
        self.stop_head = nn.Sequential(nn.Linear(LATENT, width // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, 8))
        self.q_head = nn.Sequential(nn.Linear(LATENT, width // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, bf.N_ACT))
        self.policy_head = nn.Sequential(nn.Linear(LATENT, width // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, bf.N_ACT))
        valid = torch.zeros(bf.N_ACT, R_MAX, dtype=torch.bool)
        for a in Act:
            valid[a, : N_RESULTS[a]] = True
        self.register_buffer("valid", valid)

    def encode(self, numeric, last, source):
        x = torch.cat([numeric, self.last_emb(last).flatten(1), self.source_emb(source)], dim=1)
        return self.encoder(x)

    def step(self, z, action, pair, hours):
        x = torch.cat([z, self.act_emb(action), self.pair_emb(pair), hours[:, None]], dim=1)
        return self.norm(z + self.transition(x))

    def result_logits(self, z):
        logits = self.result_head(z).view(-1, bf.N_ACT, R_MAX)
        return logits.masked_fill(~self.valid, -1e9)


def _inputs(B):
    """Typed belief rows -> (numeric features, last-result indices, source index)."""
    since = B[:, bf.SINCE]
    numeric = np.concatenate(
        [
            B[:, _NUMERIC] / _SCALE,
            # Per action: how often, how long ago, and three flags that make
            # "just did this" and "never did this" stand out.
            np.log1p(np.minimum(B[:, bf.COUNT], COUNT_CLIP)) / np.log1p(COUNT_CLIP),
            np.log1p(since) / np.log1p(bf.NEVER),
            since == 0,
            since <= 2,
            since >= bf.NEVER,
            B[:, bf.N_FEATURES :],
        ],
        axis=1,
    ).astype(np.float32)
    last = B[:, bf.LAST].astype(np.int64) + LAST_OFFSET
    return numeric, last, B[:, bf.SOURCE].astype(np.int64)


class NeuralModel:
    def __init__(self, hidden_features=(), seed=0, epochs=EPOCHS, unroll=UNROLL, categorical_value=True, width=256, encoder_layers=1,
                 dropout=0.0, weight_decay=1e-4, patience=None, validation=0.1):
        """With `categorical_value`, the value of carrying on is the expected
        utility over predicted outcome classes minus a predicted time cost,
        instead of a single regressed number.

        With `patience`, a share `validation` of the training episodes is set
        aside; training stops once the loss on them has not improved for
        `patience` epochs, and the weights from the best epoch are kept."""
        self.hidden = list(hidden_features)
        self.seed, self.epochs, self.unroll = seed, epochs, unroll
        self.categorical_value = categorical_value
        self.width, self.encoder_layers = width, encoder_layers
        self.dropout, self.weight_decay, self.patience, self.validation = dropout, weight_decay, patience, validation

    def _see(self, B):
        if not self.hidden:
            return B
        B = B.copy()
        B[:, self.hidden] = 0
        return B

    # -- training --------------------------------------------------------------

    def fit(self, data, log=None):
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        B = self._see(data["B"])
        order = np.lexsort((B[:, bf.STEPS], data["episode"]))
        B = B[order]
        episode, action, result = data["episode"][order], data["action"][order], data["result"][order]
        minutes, ret, on_policy = data["minutes"][order], data["ret"][order], data["on_policy"][order]
        self.n_sources = int(data["B"][:, bf.SOURCE].max()) + 1
        self.minutes_table = fit_minutes(B, action, result, minutes, self.n_sources)
        self.result_prior = {}
        for a in bf.WORKING:
            counts = np.bincount(result[action == a], minlength=N_RESULTS[a]) + 0.5
            self.result_prior[a] = counts / counts.sum()
        self.state_dim = LATENT + 3

        n = len(B)
        numeric, last, source = (torch.from_numpy(x) for x in _inputs(B))
        t_action = torch.from_numpy(action.astype(np.int64))
        t_result = torch.from_numpy(result.astype(np.int64))
        t_planned = torch.from_numpy(data["planned"][order].astype(np.int64))
        t_pair = torch.from_numpy((PAIR_OFFSET[action] + result).astype(np.int64))
        t_hours = torch.from_numpy((minutes / 60).astype(np.float32))
        t_close = torch.from_numpy(data["close_ok"][order].astype(np.float32))
        t_esc = torch.from_numpy(data["esc_ok"][order].astype(np.float32))
        t_ret = torch.from_numpy(ret.astype(np.float32))
        # ret = utility of the outcome class minus a time cost in [0, TIME_WEIGHT]
        cls = np.abs((ret[:, None] + bf.TIME_WEIGHT / 2) - OUTCOME_UTILITY[None, :]).argmin(axis=1)
        t_cls = torch.from_numpy(cls.astype(np.int64))
        t_cost = torch.from_numpy(((OUTCOME_UTILITY[cls] - ret) / bf.TIME_WEIGHT).astype(np.float32))
        t_on = torch.from_numpy(on_policy.astype(np.float32))
        t_multi = torch.from_numpy(N_RESULTS[action] > 1).float()
        # same_episode[k][t]: row t+k exists and belongs to the same episode as row t
        same = [torch.ones(n)]
        for k in range(1, self.unroll + 1):
            ok = np.zeros(n, dtype=np.float32)
            ok[: n - k] = episode[k:] == episode[: n - k]
            same.append(torch.from_numpy(ok))

        self.net = net = Net(self.n_sources, numeric.shape[1] - len(_NUMERIC) - PER_ACTION * bf.N_ACT, self.width, self.encoder_layers, self.dropout)
        rows_train, rows_val = torch.arange(n), None
        if self.patience:
            ids = np.unique(episode)
            held = np.random.default_rng(self.seed).choice(ids, max(1, int(len(ids) * self.validation)), replace=False)
            is_val = np.isin(episode, held)
            rows_train, rows_val = torch.from_numpy(np.flatnonzero(~is_val)), torch.from_numpy(np.flatnonzero(is_val))
        n_train = len(rows_train)
        steps_per_epoch = (n_train + BATCH - 1) // BATCH
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=self.epochs * steps_per_epoch)
        gen = torch.Generator().manual_seed(self.seed)

        def batch_loss(t):
            z = net.encode(numeric[t], last[t], source[t])
            loss = 0.0
            for k in range(self.unroll):
                rows = (t + k).clamp(max=n - 1)
                w = same[k][t]
                norm = w.sum().clamp(min=1)
                logits = net.result_logits(z)[torch.arange(len(t)), t_action[rows]]
                ce = F.cross_entropy(logits, t_result[rows], reduction="none")
                stop = net.stop_head(z)
                q = net.q_head(z).gather(1, t_action[rows][:, None])[:, 0]
                on = t_on[rows]
                loss = loss + (
                    (w * t_multi[rows] * ce).sum()
                    + (w * F.binary_cross_entropy_with_logits(stop[:, 0], t_close[rows], reduction="none")).sum()
                    + (w * F.binary_cross_entropy_with_logits(stop[:, 1], t_esc[rows], reduction="none")).sum()
                    + (w * on * (stop[:, 2] - t_ret[rows]) ** 2).sum()
                    + (w * on * F.cross_entropy(stop[:, 3:7], t_cls[rows], reduction="none")).sum()
                    + (w * on * (stop[:, 7] - t_cost[rows]) ** 2).sum()
                    + 0.5 * (w * on * (q - t_ret[rows]) ** 2).sum()
                    + (w * on * F.cross_entropy(net.policy_head(z), t_planned[rows], reduction="none")).sum()
                ) / norm
                z = net.step(z, t_action[rows], t_pair[rows], t_hours[rows])
                nxt = (t + k + 1).clamp(max=n - 1)
                with torch.no_grad():
                    training = net.training
                    net.eval()  # the target is encoded without dropout
                    target = net.encode(numeric[nxt], last[nxt], source[nxt])
                    net.train(training)
                w_next = same[k + 1][t]
                loss = loss + 0.5 * (w_next * ((z - target) ** 2).mean(dim=1)).sum() / w_next.sum().clamp(min=1)
            return loss

        best, best_state, stale = float("inf"), None, 0
        self.epochs_run = 0
        for epoch in range(self.epochs):
            net.train()
            perm = rows_train[torch.randperm(n_train, generator=gen)]
            total = 0.0
            for i in range(0, n_train, BATCH):
                loss = batch_loss(perm[i : i + BATCH])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
                total += loss.item()
            self.epochs_run = epoch + 1
            message = f"    epoch {epoch + 1}/{self.epochs}: loss {total / steps_per_epoch:.4f}"
            if rows_val is not None:
                net.eval()
                with torch.no_grad():
                    parts = [batch_loss(rows_val[i : i + 4 * BATCH]).item() * len(rows_val[i : i + 4 * BATCH]) for i in range(0, len(rows_val), 4 * BATCH)]
                val = sum(parts) / len(rows_val)
                message += f"  validation {val:.4f}"
                if val < best:
                    best, stale = val, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    stale += 1
            if log:
                log(message)
            if rows_val is not None and stale >= self.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return self

    # -- the interface the planner uses ----------------------------------------
    # A planning state is [latent | clock | steps | source]. Methods that take a
    # state also accept typed beliefs and encode them first.

    def start(self, B):
        B = self._see(B)
        with torch.no_grad():
            z = self.net.encode(*(torch.from_numpy(x) for x in _inputs(B))).numpy()
        return np.concatenate([z, B[:, [bf.CLOCK, bf.STEPS, bf.SOURCE]]], axis=1).astype(np.float32)

    def _state(self, X):
        return X if X.shape[1] == self.state_dim else self.start(X)

    def _z(self, X):
        return torch.from_numpy(np.ascontiguousarray(self._state(X)[:, :LATENT]))

    def step(self, S, a, r):
        minutes = self.minutes_table[a][r, S[:, LATENT + 2].astype(int)]
        n = len(S)
        with torch.no_grad():
            z = self.net.step(
                self._z(S),
                torch.full((n,), int(a)),
                torch.full((n,), int(PAIR_OFFSET[a] + r)),
                torch.from_numpy((minutes / 60).astype(np.float32)),
            ).numpy()
        out = np.empty_like(S)
        out[:, :LATENT] = z
        out[:, LATENT] = S[:, LATENT] + minutes
        out[:, LATENT + 1] = S[:, LATENT + 1] + 1
        out[:, LATENT + 2] = S[:, LATENT + 2]
        return out

    def clock(self, S):
        return S[:, LATENT]

    def steps(self, S):
        return S[:, LATENT + 1]

    def result_proba(self, a, X):
        with torch.no_grad():
            logits = self.net.result_logits(self._z(X))[:, int(a), : N_RESULTS[a]]
            return torch.softmax(logits, dim=1).numpy().astype(np.float64)

    def minutes(self, a, r, B):
        return self.minutes_table[a][r, self._see(B)[:, bf.SOURCE].astype(int)]

    def _stop(self, X):
        with torch.no_grad():
            return self.net.stop_head(self._z(X))

    def p_close_ok(self, X):
        return torch.sigmoid(self._stop(X)[:, 0]).numpy().astype(np.float64)

    def p_escalate_ok(self, X):
        return torch.sigmoid(self._stop(X)[:, 1]).numpy().astype(np.float64)

    def value(self, X):
        stop = self._stop(X)
        if not self.categorical_value:
            return stop[:, 2].numpy().astype(np.float64)
        expected = torch.softmax(stop[:, 3:7], dim=1) @ torch.from_numpy(OUTCOME_UTILITY)
        return (expected - bf.TIME_WEIGHT * stop[:, 7].clamp(0, 1)).numpy().astype(np.float64)

    def prior(self, X):
        """Probability that a competent agent intends each action here."""
        with torch.no_grad():
            return torch.softmax(self.net.policy_head(self._z(X)), dim=1).numpy().astype(np.float64)

    def q_direct(self, X):
        with torch.no_grad():
            return self.net.q_head(self._z(X)).numpy().astype(np.float64)
