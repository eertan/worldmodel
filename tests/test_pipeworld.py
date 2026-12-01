import dataclasses

import pytest

from pipeworld import domain as d
from pipeworld.domain import Act
from pipeworld.episode import Episode, verify
from pipeworld.policies import DiagnoseAll, Oracle, RandomPolicy, RerunFirst, Runbook, run_episode
from pipeworld.world import Knobs, World, is_valid

CASES = World(seed=3).cases(1500)


def make_case(faults, **over):
    base = dict(
        case_id=0, seed=11, source=0, source_kind="bank", weekday=2, month_end=False,
        post_holiday=False, deadline=180, faults=tuple(sorted(faults)), late_eta=40,
        outage_recover=40, silent_format=True, resend_success=1.0, resend_latency=30.0,
        integrity_blind=0.0, transient_persist=0.0, rerun_minutes=20, noise=0.0,
    )
    base.update(over)
    return d.Case(**base)


def play(case, actions):
    ep = Episode(case)
    ctx = ep.reset()
    results = [ep.step(a) for a in actions]
    return ctx, results, ep


def test_same_seed_gives_same_stream():
    assert World(seed=3).cases(200) == CASES[:200]
    assert World(seed=4).cases(200) != CASES[:200]


def test_replay_is_deterministic_and_trials_differ():
    differing = 0
    for case in CASES[:300]:
        a, ep_a = run_episode(case, Runbook())
        b, ep_b = run_episode(case, Runbook())
        assert a == b and ep_a.trajectory == ep_b.trajectory
        differing += run_episode(case, Runbook(), trial=1)[1].trajectory != ep_a.trajectory
    assert differing > 0


def test_same_action_sees_same_luck_on_different_paths():
    case = make_case([d.MISSING_FILE], resend_success=0.5)
    direct = play(case, [Act.REQUEST_RESEND])[1][-1]
    after_checks = play(case, [Act.CHECK_CALENDAR, Act.READ_JOB_LOG, Act.REQUEST_RESEND])[1][-1]
    assert direct == after_checks


def test_every_generated_case_passes_the_two_way_validity_check():
    assert all(is_valid(c) for c in CASES)


def test_validity_check_rejects_a_fault_that_another_fix_makes_irrelevant():
    # Once the holiday calendar is applied the source is skipped, so the format
    # change would never need fixing.
    assert not is_valid(make_case([d.HOLIDAY_MISMATCH, d.FORMAT_CHANGE]))
    assert d.HOLIDAY_MISMATCH not in [f for c in CASES if d.FORMAT_CHANGE in c.faults for f in c.faults]


def test_context_hides_the_cause():
    ctx = Episode(CASES[0]).reset()
    assert set(ctx) == {
        "case_id", "source", "source_kind", "weekday", "month_end", "post_holiday", "deadline", "symptom",
    }


def test_completed_rerun_can_leave_a_wrong_report():
    case = make_case([d.PARTIAL_FILE])
    ctx, results, ep = play(case, [Act.RERUN_JOB, Act.CLOSE_CASE])
    assert ctx["symptom"] == "report_flagged"
    assert results[0] == "completed"
    assert verify(ep).status == "false_resolution"


def test_fix_then_rerun_resolves():
    case = make_case([d.PARTIAL_FILE])
    _, results, ep = play(case, [Act.REQUEST_RESEND, Act.RERUN_JOB, Act.VERIFY_OUTPUT, Act.CLOSE_CASE])
    assert results[:3] == ["received", "completed", "controls_ok"]
    assert verify(ep).status == "resolved"


def test_job_log_shows_only_the_first_blocker():
    case = make_case([d.EXPIRED_CREDENTIAL, d.MISSING_FILE])
    _, results, _ = play(case, [Act.READ_JOB_LOG, Act.ROTATE_CREDENTIAL, Act.RERUN_JOB, Act.READ_JOB_LOG])
    assert results[0] == "auth_error" and results[3] == "no_input"


def test_late_file_arrives_by_waiting():
    case = make_case([d.LATE_FILE], late_eta=50)
    _, results, ep = play(case, [Act.CHECK_FILE_ARRIVAL, Act.WAIT_60, Act.CHECK_FILE_ARRIVAL, Act.RERUN_JOB, Act.CLOSE_CASE])
    assert results[0] == "absent" and results[2] == "present"
    assert verify(ep).status == "resolved"


def test_verify_output_can_miss_a_stale_fx_rate_but_the_fx_check_does_not():
    missed = 0
    for seed in range(200):
        case = make_case([d.STALE_FX], seed=seed)
        _, results, _ = play(case, [Act.VERIFY_OUTPUT, Act.CHECK_FX_FEED])
        missed += results[0] == "controls_ok"
        assert results[1] == "stale"
    assert 60 < missed < 140


def test_wrong_repairs_are_counted_and_can_do_damage():
    case = make_case([d.TRANSIENT_CRASH])
    _, _, ep = play(case, [Act.APPLY_HOLIDAY_CALENDAR, Act.UPDATE_MAPPING, Act.RERUN_JOB, Act.CLOSE_CASE])
    out = verify(ep)
    assert out.harmful == 1 and out.unnecessary == 1
    assert out.status == "false_resolution"  # the source that did send data was skipped


def test_escalation_is_right_only_when_the_case_cannot_be_fixed():
    assert verify(play(make_case([d.LEDGER_LOCK]), [Act.ESCALATE])[2]).status == "escalated_ok"
    assert verify(play(make_case([d.STALE_FX]), [Act.ESCALATE])[2]).status == "escalated_unnecessary"


def test_missing_the_deadline_is_a_timeout():
    case = make_case([d.LATE_FILE], late_eta=50)
    _, _, ep = play(case, [Act.WAIT_60, Act.WAIT_60, Act.WAIT_60, Act.WAIT_60])
    assert ep.done and verify(ep).status == "timeout"
    with pytest.raises(RuntimeError):
        ep.step(Act.RERUN_JOB)


def test_clone_branches_independently():
    ep = Episode(make_case([d.PARTIAL_FILE]))
    ep.reset()
    branch = ep.clone()
    branch.step(Act.REQUEST_RESEND)
    branch.step(Act.RERUN_JOB)
    assert branch._report_correct() and not ep._report_correct()
    assert ep.steps == 0 and ep.trajectory == []


def test_policy_ordering_leaves_room_to_improve():
    def success(policy):
        return sum(run_episode(c, policy())[0].success for c in CASES) / len(CASES)

    oracle, runbook, rerun, rand = (success(p) for p in (Oracle, Runbook, RerunFirst, RandomPolicy))
    assert oracle > 0.93
    assert 0.6 < runbook < 0.85
    assert oracle - runbook > 0.1
    assert runbook > rerun > rand
    assert success(lambda: Runbook(verify_output=False)) < runbook


def test_all_policies_finish_every_case():
    for policy in (Oracle, Runbook, RerunFirst, DiagnoseAll, RandomPolicy):
        for case in CASES[:300]:
            out, ep = run_episode(case, policy())
            assert ep.done and out.steps <= d.MAX_STEPS


def test_drift_changes_sources_and_is_logged():
    world = World(seed=5, knobs=Knobs(drift_rate=0.05))
    world.cases(400)
    assert len(world.drift_log) > 5
    still = World(seed=5)
    still.cases(400)
    assert still.drift_log == []


def test_recurring_exceptions_shift_what_happens_in_their_context():
    world = World(seed=1, knobs=Knobs(quirk_rate=1.0))
    quirk = world.sources[0]["quirks"]["month_end"]
    _, boosted = World._effective(world.sources[0], ["month_end"])
    _, plain = World._effective(world.sources[0], [])
    fault = quirk["boost"][0]
    assert boosted[fault] > plain[fault]


def test_case_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CASES[0].faults = ()
