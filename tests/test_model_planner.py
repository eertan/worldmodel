import numpy as np
import pytest

from pipeworld import belief as bf
from pipeworld import planner as pl
from pipeworld.dataset import collect, collect_agent, merge
from pipeworld.domain import Act
from pipeworld.episode import Episode
from pipeworld.model import OutcomeModel
from pipeworld.world import World


@pytest.fixture(scope="module")
def setup():
    world = World(seed=11)
    data = collect(world.cases(2000))
    return world, data, OutcomeModel().fit(data)


def test_belief_records_only_what_was_observed():
    case = World(seed=2).cases(1)[0]
    ep = Episode(case)
    b = bf.initial(ep.reset())
    assert b[bf.CLOCK] == 0 and (b[bf.SINCE] == bf.NEVER).all() and (b[bf.LAST] == 0).all()
    bf.advance(b[None, :], Act.READ_JOB_LOG, 3, 4)
    bf.advance(b[None, :], Act.RERUN_JOB, 1, 20)
    assert b[bf.CLOCK] == 24 and b[bf.STEPS] == 2
    assert b[bf.LAST[Act.READ_JOB_LOG]] == 4 and b[bf.SINCE[Act.READ_JOB_LOG]] == 1
    assert b[bf.SINCE[Act.RERUN_JOB]] == 0 and b[bf.COUNT[Act.RERUN_JOB]] == 1
    assert b[bf.SINCE[Act.WAIT_15]] == bf.NEVER


def test_dataset_rows_line_up(setup):
    _, data, _ = setup
    n = len(data["action"])
    assert data["B"].shape == (n, bf.N_FEATURES)
    assert all(len(v) == n for v in data.values())
    # A belief never includes the result of the action about to be taken.
    first = np.flatnonzero(data["B"][:, bf.STEPS] == 0)
    assert (data["B"][first][:, bf.LAST] == 0).all()
    # Return is constant within an episode.
    for e in np.unique(data["episode"])[:50]:
        assert len(set(data["ret"][data["episode"] == e])) == 1


def test_result_predictions_are_distributions_and_beat_frequencies(setup):
    world, _, model = setup
    held = collect(world.cases(600), seed=5)
    for a in (Act.RERUN_JOB, Act.VERIFY_OUTPUT, Act.READ_JOB_LOG):
        rows = held["action"] == a
        P = model.result_proba(a, held["B"][rows])
        assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6) and (P >= 0).all()
        y = held["result"][rows]
        nll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean()
        base = -np.log(model.result_prior[a][y]).mean()
        assert nll < base


def test_predictions_compose_into_a_multi_step_rollout(setup):
    _, data, model = setup
    B = data["B"][:5].copy()
    for a in (Act.READ_JOB_LOG, Act.RERUN_JOB, Act.VERIFY_OUTPUT):
        r = int(model.result_proba(a, B).argmax(axis=1)[0])
        bf.advance(B, a, r, model.minutes(a, r, B))
    assert (B[:, bf.STEPS] == data["B"][:5, bf.STEPS] + 3).all()
    assert (B[:, bf.CLOCK] > data["B"][:5, bf.CLOCK]).all()


def test_planner_returns_a_value_for_every_action_at_any_depth(setup):
    _, data, model = setup
    B = data["B"][:6]
    for depth in (1, 2):
        Q = pl.q_values(model, B, depth, 180)
        assert Q.shape == (6, bf.N_ACT) and np.isfinite(Q).all()
        live = Q[Q != pl.DOMINATED]
        assert live.max() <= bf.U_RESOLVED + 1e-6 and live.min() >= bf.U_FALSE_RESOLUTION - bf.TIME_WEIGHT - 1e-6


def test_prior_guided_search_only_picks_actions_the_prior_allows(setup):
    _, data, model = setup
    B = data["B"][:40]
    pi = model.prior(B)
    assert pi.shape == (40, bf.N_ACT) and np.allclose(pi.sum(axis=1), 1.0, atol=1e-5)
    Q = pl.q_values(model, B, 2, 180, prior_k=4)
    chosen = Q.argmax(axis=1)
    for i, a in enumerate(chosen):
        if a not in (Act.CLOSE_CASE, Act.ESCALATE):
            assert pi[i, a] >= np.sort(pi[i, bf.WORKING])[-4]


def test_a_large_margin_makes_the_agent_stop_at_once(setup):
    _, data, model = setup
    B = data["B"][:40]
    stops = (Act.CLOSE_CASE, Act.ESCALATE)
    assert all(a in stops for a in pl.lookahead(1, margin=5.0)(model, B, 180))
    assert (pl.lookahead(1, margin=0.0)(model, B, 180) == pl.lookahead(1)(model, B, 180)).all()


def test_predictable_checks_are_ruled_out(setup):
    _, data, model = setup
    B = data["B"][:200]
    Q = pl.q_values(model, B, 1, 180)
    P = model.result_proba(Act.CHECK_CALENDAR, B)
    known = P.max(axis=1) > pl.CERTAIN
    assert known.any()
    assert (Q[known, Act.CHECK_CALENDAR] == pl.DOMINATED).all()


def test_agent_plays_cases_to_the_end_and_can_be_recorded(setup):
    world, data, model = setup
    cases = world.cases(40)
    outs = pl.run_agent(cases, model, pl.lookahead(1))
    assert len(outs) == 40 and all(o is not None for o in outs)
    more = collect_agent(cases, model, pl.lookahead(1), eps=0.2, seed=1)
    merged = merge(data, more)
    assert len(merged["action"]) == len(data["action"]) + len(more["action"])


def test_neural_model_matches_the_planner_interface():
    from pipeworld.neural import LATENT, NeuralModel

    world = World(seed=11)
    data = collect(world.cases(600))
    model = NeuralModel(epochs=1).fit(data)
    B = data["B"][:8]
    S = model.start(B)
    assert S.shape == (8, LATENT + 3)
    assert np.allclose(model.clock(S), B[:, bf.CLOCK]) and np.allclose(model.steps(S), B[:, bf.STEPS])
    P = model.result_proba(Act.RERUN_JOB, S)
    assert P.shape == (8, 2) and np.allclose(P.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(P, model.result_proba(Act.RERUN_JOB, B), atol=1e-6)  # beliefs are encoded on the way in
    S2 = model.step(S, Act.RERUN_JOB, 1)
    assert (model.steps(S2) == model.steps(S) + 1).all() and (model.clock(S2) > model.clock(S)).all()
    assert not np.allclose(S2[:, :LATENT], S[:, :LATENT])
    assert np.allclose(model.prior(S).sum(axis=1), 1.0, atol=1e-5)
    for depth in (1, 2):
        Q = pl.q_values(model, S, depth, 180, prior_k=4)
        assert Q.shape == (8, bf.N_ACT) and np.isfinite(Q).all()
    assert len(pl.run_agent(world.cases(10), model, pl.lookahead(2, prior_k=4))) == 10


def test_reanalyse_relabels_targets_and_leaves_facts_alone(setup):
    from pipeworld.phase2 import reanalyse

    _, data, model = setup
    small = {k: v[:300] for k, v in data.items()}
    out = reanalyse(small, model, 180, depth=1)
    for k in ("B", "action", "result", "minutes", "close_ok", "esc_ok", "episode"):
        assert (out[k] == small[k]).all()
    assert out["on_policy"].all() and out["ret"].shape == small["ret"].shape
    assert out["ret"].max() <= bf.U_RESOLVED + 1e-6 and out["ret"].min() >= bf.U_FALSE_RESOLUTION - bf.TIME_WEIGHT - 1e-6
    assert set(np.unique(out["planned"])) <= set(range(bf.N_ACT))


def test_fitted_q_learns_action_values_without_a_result_model(setup):
    from pipeworld.modelfree import FittedQ, greedy, next_row

    world, data, _ = setup
    nxt = next_row(np.array([0, 1, 0, 1, 1]))
    assert list(nxt) == [2, 3, -1, 4, -1]
    small = {k: v[:6000] for k, v in data.items()}
    cases = world.cases(20)
    model = FittedQ(cases[0].deadline, iterations=1).fit(small)
    Q = model.q_direct(small["B"][:50])
    assert Q.shape == (50, bf.N_ACT) and np.isfinite(Q).all()
    outcomes = pl.run_agent(cases, model, greedy(0.02))
    assert all(o is not None for o in outcomes)
