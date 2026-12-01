"""Scripted policies: a runbook baseline, weaker variants for data diversity,
and an oracle that reads the hidden faults to give an upper bound."""

import random

from . import domain as d
from .domain import Act
from .episode import Episode, verify


class Policy:
    """Subclasses write `_flow` as a generator: yield an action, receive its result."""

    name = "policy"
    sees_hidden_state = False

    def start(self, ctx, case=None):
        self._gen = self._flow(ctx, case)
        return next(self._gen)

    def act(self, result):
        return self._gen.send(result)

    def _flow(self, ctx, case):
        raise NotImplementedError


class Runbook(Policy):
    """What a careful on-call engineer's written procedure would do."""

    def __init__(self, verify_output=True):
        self.verify_output = verify_output
        self.name = "runbook" if verify_output else "runbook_no_verify"

    def _flow(self, ctx, case=None):
        produced = flagged = ctx["symptom"] == "report_flagged"
        dead_ends = crashes = reruns = unreadable = 0
        while True:
            if produced:
                if not flagged:
                    if not self.verify_output:
                        yield Act.CLOSE_CASE
                    r = yield Act.VERIFY_OUTPUT
                    if r == "controls_ok":
                        yield Act.CLOSE_CASE
                    if r == "missing":
                        produced = False
                        continue
                flagged = False
                # The report exists but is wrong: look for a silent cause.
                fixed = False
                r = yield Act.CHECK_FILE_INTEGRITY
                if r == "short":
                    fixed = (yield Act.REQUEST_RESEND) == "received"
                elif r == "oversize":
                    yield Act.DEDUPE_FILE
                    fixed = True
                else:
                    r = yield Act.INSPECT_SCHEMA
                    if r == "mismatch":
                        yield Act.UPDATE_MAPPING
                        fixed = True
                    elif (yield Act.CHECK_FX_FEED) == "stale":
                        yield Act.REFRESH_FX
                        fixed = True
                if not fixed:
                    dead_ends += 1
                    if dead_ends >= 2:
                        yield Act.ESCALATE
            else:
                r = yield Act.READ_JOB_LOG
                if r == "unreadable":
                    unreadable += 1
                    if unreadable < 3:
                        continue
                elif r == "lock_error":
                    yield Act.ESCALATE
                elif r == "auth_error":
                    yield Act.ROTATE_CREDENTIAL
                elif r == "connection_error":
                    for _ in range(8):
                        if (yield Act.CHECK_UPSTREAM) == "up":
                            break
                        yield Act.WAIT_15
                elif r == "parse_error":
                    yield Act.UPDATE_MAPPING
                elif r == "no_input":
                    if (yield Act.CHECK_CALENDAR) == "holiday":
                        yield Act.APPLY_HOLIDAY_CALENDAR
                    else:
                        have_file = False
                        for attempt in range(4):
                            if (yield Act.CHECK_FILE_ARRIVAL) == "present":
                                have_file = True
                                break
                            if attempt == 0:
                                yield Act.WAIT_60
                            elif (yield Act.REQUEST_RESEND) == "received":
                                have_file = True
                                break
                        if not have_file:
                            yield Act.ESCALATE
                elif r == "crash":
                    crashes += 1
                    if crashes > 3:
                        yield Act.ESCALATE
            reruns += 1
            if reruns > 8:
                yield Act.ESCALATE
            produced = (yield Act.RERUN_JOB) == "completed"


class RerunFirst(Policy):
    """Rerun and trust a completed job. Falls back to the runbook if it fails."""

    name = "rerun_first"

    def _flow(self, ctx, case=None):
        for _ in range(2):
            if (yield Act.RERUN_JOB) == "completed":
                yield Act.CLOSE_CASE
        yield from Runbook()._flow({"symptom": "report_missing"})


class DiagnoseAll(Policy):
    """Run every check, apply every indicated fix, rerun, verify."""

    name = "diagnose_all"

    def _flow(self, ctx, case=None):
        holiday = (yield Act.CHECK_CALENDAR) == "holiday"
        if holiday:
            yield Act.APPLY_HOLIDAY_CALENDAR
        else:
            if (yield Act.CHECK_FILE_ARRIVAL) == "absent":
                yield Act.REQUEST_RESEND
            r = yield Act.CHECK_FILE_INTEGRITY
            if r == "short":
                yield Act.REQUEST_RESEND
            elif r == "oversize":
                yield Act.DEDUPE_FILE
            if (yield Act.INSPECT_SCHEMA) == "mismatch":
                yield Act.UPDATE_MAPPING
        if (yield Act.CHECK_FX_FEED) == "stale":
            yield Act.REFRESH_FX
        if (yield Act.CHECK_CREDENTIALS) == "expired":
            yield Act.ROTATE_CREDENTIAL
        if (yield Act.CHECK_UPSTREAM) == "down":
            yield Act.WAIT_60
        for _ in range(3):
            if (yield Act.RERUN_JOB) == "completed":
                if (yield Act.VERIFY_OUTPUT) == "controls_ok":
                    yield Act.CLOSE_CASE
                break
        yield Act.ESCALATE


class RandomPolicy(Policy):
    """Uniformly random valid actions. For action coverage in training data."""

    name = "random"

    def _flow(self, ctx, case=None):
        rng = random.Random(ctx["case_id"])
        working = [a for a in Act if a not in d.TERMINAL]
        while True:
            x = rng.random()
            if x < 0.08:
                yield Act.CLOSE_CASE
            elif x < 0.10:
                yield Act.ESCALATE
            else:
                yield rng.choice(working)


class Oracle(Policy):
    """Reads the hidden faults. Upper bound: what luck and the deadline allow."""

    name = "oracle"
    sees_hidden_state = True

    def _flow(self, ctx, case):
        f = set(case.faults)
        if d.LEDGER_LOCK in f:
            yield Act.ESCALATE
        clock = 0
        if d.EXPIRED_CREDENTIAL in f:
            yield Act.ROTATE_CREDENTIAL
            clock += 30
        if d.HOLIDAY_MISMATCH in f:
            yield Act.APPLY_HOLIDAY_CALENDAR
        if d.FORMAT_CHANGE in f:
            yield Act.UPDATE_MAPPING
            clock += 25
        if d.DUPLICATE_FILE in f:
            yield Act.DEDUPE_FILE
        if d.STALE_FX in f:
            for _ in range(4):
                if (yield Act.REFRESH_FX) == "refreshed":
                    break
        late_and_slow = d.LATE_FILE in f and case.late_eta > clock + 60
        if f & {d.MISSING_FILE, d.PARTIAL_FILE} or late_and_slow:
            for _ in range(5):
                if (yield Act.REQUEST_RESEND) == "received":
                    break
            else:
                yield Act.ESCALATE
        for _ in range(6):
            if (yield Act.RERUN_JOB) == "completed":
                yield Act.CLOSE_CASE
            yield Act.WAIT_15
        yield Act.ESCALATE


def run_episode(case, policy, trial=0):
    """Play one case to the end. Returns (outcome, episode)."""
    ep = Episode(case, trial)
    ctx = ep.reset()
    action = policy.start(ctx, case if policy.sees_hidden_state else None)
    while True:
        result = ep.step(action)
        if ep.done:
            return verify(ep), ep
        action = policy.act(result)
