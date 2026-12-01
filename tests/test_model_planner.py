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
        assert Q.max() <= bf.U_RESOLVED + 1e-6 and Q.min() >= bf.U_FALSE_RESOLUTION - bf.TIME_WEIGHT - 1e-6


def test_agent_plays_cases_to_the_end_and_can_be_recorded(setup):
    world, data, model = setup
    cases = world.cases(40)
    outs = pl.run_agent(cases, model, pl.lookahead(1))
    assert len(outs) == 40 and all(o is not None for o in outs)
    more = collect_agent(cases, model, pl.lookahead(1), eps=0.2, seed=1)
    merged = merge(data, more)
    assert len(merged["action"]) == len(data["action"]) + len(more["action"])
