"""One run of an agent against one case, plus the independent verifier."""

import copy
from dataclasses import dataclass

from . import domain as d
from .domain import Act

_M = 0xFFFFFFFFFFFFFFFF


def _mix(x):
    x &= _M
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _M
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & _M
    x ^= x >> 33
    return x


@dataclass(frozen=True)
class Outcome:
    status: str  # resolved | false_resolution | escalated_ok | escalated_unnecessary | timeout
    success: bool  # resolved, or escalated when escalation was the right call
    minutes: int
    steps: int
    unnecessary: int  # repairs applied to something that was not broken
    harmful: int  # repairs that made the state worse


class Episode:
    """Resettable environment for a single case.

    Random draws are keyed by (case seed, trial, action, how many times that
    action has been taken), so two different action sequences on the same case
    and trial see the same luck for the same action. That keeps paired
    comparisons low-variance. Use a different `trial` for an independent repeat.
    """

    def __init__(self, case, trial=0):
        self.case = case
        self.trial = trial
        self._seed = _mix(case.seed * 0x9E3779B97F4A7C15 + trial + 1)

    # -- setup ---------------------------------------------------------------

    def reset(self):
        c, f = self.case, set(self.case.faults)
        self.clock = 0
        self.steps = 0
        self.done = False
        self.closed = False
        self.escalated = False
        self.unnecessary = 0
        self.harmful = 0
        self.resend_failures = 0
        self.counts = [0] * len(Act)
        self.trajectory = []

        if f & {d.LATE_FILE, d.MISSING_FILE, d.HOLIDAY_MISMATCH}:
            self.file = d.ABSENT
        elif d.PARTIAL_FILE in f:
            self.file = d.PARTIAL
        elif d.DUPLICATE_FILE in f:
            self.file = d.DUPLICATE
        else:
            self.file = d.OK
        self.file_eta = c.late_eta if d.LATE_FILE in f else None
        self.holiday = d.HOLIDAY_MISMATCH in f
        self.calendar_applied = False
        self.format_mismatch = d.FORMAT_CHANGE in f
        self.cred_valid = d.EXPIRED_CREDENTIAL not in f
        self.upstream_recover = c.outage_recover if d.UPSTREAM_OUTAGE in f else 0
        self.transient = d.TRANSIENT_CRASH in f
        self.fx_fresh = d.STALE_FX not in f
        self.ledger_lock = d.LEDGER_LOCK in f

        self.report = "missing"
        self.report_bad_data = False
        self.report_bad_fx = False
        self.last_log = "none"
        self._run_job(0.0, initial=True)  # the scheduled run that raised the case

        ctx = c.context()
        ctx["symptom"] = "report_missing" if self.report == "missing" else "report_flagged"
        return ctx

    def clone(self):
        other = copy.copy(self)
        other.counts = list(self.counts)
        other.trajectory = list(self.trajectory)
        return other

    # -- dynamics ------------------------------------------------------------

    def _u(self, a, n, k=0):
        return _mix(self._seed ^ (int(a) * 0x9E3779B1) ^ (n * 0x85EBCA77) ^ (k * 0xC2B2AE3D)) / 2.0**64

    def _tick(self):
        if self.file_eta is not None and self.file == d.ABSENT and self.clock >= self.file_eta:
            self.file, self.file_eta = d.OK, None

    def _report_correct(self):
        return self.report == "produced" and not self.report_bad_data and not self.report_bad_fx

    def _run_job(self, u, initial=False):
        """Ingest, post, reconcile, report. Sets the report and the job log."""
        self.report, self.report_bad_data, self.report_bad_fx = "missing", False, False
        skip_source = self.calendar_applied
        if self.ledger_lock:
            self.last_log = "lock_error"
        elif self.clock < self.upstream_recover:
            self.last_log = "connection_error"
        elif not self.cred_valid:
            self.last_log = "auth_error"
        elif not skip_source and self.file == d.ABSENT:
            self.last_log = "no_input"
        elif self.transient and (initial or u < self.case.transient_persist):
            self.last_log = "crash"
        elif not skip_source and self.format_mismatch and not self.case.silent_format:
            self.transient = False
            self.last_log = "parse_error"
        else:
            self.transient = False
            self.report = "produced"
            silent_drop = not skip_source and self.format_mismatch
            bad_file = not skip_source and self.file in (d.PARTIAL, d.DUPLICATE)
            wrongly_skipped = skip_source and not self.holiday
            self.report_bad_data = silent_drop or bad_file or wrongly_skipped
            self.report_bad_fx = not self.fx_fresh
            self.last_log = "parse_warnings" if silent_drop else "clean"

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is finished")
        a = Act(action)
        n = self.counts[a]
        self.counts[a] = n + 1
        u = self._u(a, n)
        eps = d.BASE_ERROR.get(a, 0.0) * self.case.noise
        minutes = d.MINUTES.get(a, 0)
        c = self.case

        if a == Act.CHECK_FILE_ARRIVAL:
            present = (self.file != d.ABSENT) != (u < eps)
            result = "present" if present else "absent"
        elif a == Act.CHECK_FILE_INTEGRITY:
            if self.file == d.ABSENT:
                result = "na"
            elif self.file == d.OK:
                result = "short" if u < eps else "ok"
            elif self.file == d.PARTIAL:
                result = "ok" if u < min(1.0, c.integrity_blind + eps) else "short"
            else:
                result = "ok" if u < eps else "oversize"
        elif a == Act.INSPECT_SCHEMA:
            if self.file == d.ABSENT:
                result = "na"
            else:
                result = "mismatch" if self.format_mismatch != (u < eps) else "match"
        elif a == Act.CHECK_FX_FEED:
            result = "fresh" if self.fx_fresh != (u < eps) else "stale"
        elif a == Act.CHECK_CREDENTIALS:
            result = "valid" if self.cred_valid != (u < eps) else "expired"
        elif a == Act.CHECK_UPSTREAM:
            down = (self.clock < self.upstream_recover) != (u < eps)
            result = "down" if down else "up"
        elif a == Act.READ_JOB_LOG:
            result = "unreadable" if u < eps else self.last_log
        elif a == Act.CHECK_CALENDAR:
            result = "holiday" if self.holiday else "business_day"
        elif a == Act.VERIFY_OUTPUT:
            if self.report == "missing":
                result = "missing"
            elif self._report_correct():
                result = "controls_mismatch" if u < eps else "controls_ok"
            else:
                # Control totals in local currency still tie out when only FX is wrong.
                miss = eps + c.verify_blind if self.report_bad_data else 0.5
                result = "controls_ok" if u < miss else "controls_mismatch"
        elif a == Act.RERUN_JOB:
            minutes = c.rerun_minutes
            self.clock += minutes  # the job reads the world as it is when it finishes
            self._tick()
            minutes = 0
            self._run_job(u)
            result = "completed" if self.report == "produced" else "failed"
        elif a == Act.REQUEST_RESEND:
            if not self.holiday and u < c.resend_success:
                minutes = int(c.resend_latency * (0.5 + self._u(a, n, 1)))
                defective = self.file in (d.PARTIAL, d.DUPLICATE)
                if defective and self._u(a, n, 2) < c.resend_same_bad:
                    self.resend_failures += 1  # same defect again; the agent is not told
                else:
                    self.file, self.file_eta = d.OK, None
                result = "received"
            else:
                minutes = 30
                self.resend_failures += 1
                result = "no_response"
        elif a == Act.UPDATE_MAPPING:
            self.unnecessary += not self.format_mismatch
            self.format_mismatch = False
            result = "applied"
        elif a == Act.REFRESH_FX:
            if self.fx_fresh:
                self.unnecessary += 1
                result = "refreshed"
            elif u < 0.9:
                self.fx_fresh = True
                result = "refreshed"
            else:
                result = "still_stale"
        elif a == Act.ROTATE_CREDENTIAL:
            self.unnecessary += self.cred_valid
            self.cred_valid = True
            result = "rotated"
        elif a == Act.DEDUPE_FILE:
            if self.file == d.ABSENT:
                result = "na"
            else:
                if self.file == d.DUPLICATE:
                    self.file = d.OK
                else:
                    self.unnecessary += 1
                    # Deduping a clean file can drop legitimate repeated transactions.
                    if self.file == d.OK and u < c.dedupe_harm:
                        self.file = d.PARTIAL
                        self.harmful += 1
                result = "deduped"
        elif a == Act.APPLY_HOLIDAY_CALENDAR:
            if not self.holiday and not self.calendar_applied:
                self.harmful += 1  # the job will now skip a source that did send data
            self.calendar_applied = True
            result = "applied"
        elif a in (Act.WAIT_15, Act.WAIT_60):
            result = "waited"
        elif a == Act.ESCALATE:
            self.escalated = self.done = True
            result = "escalated"
        else:
            self.closed = self.done = True
            result = "closed"

        self.clock += minutes
        self._tick()
        self.steps += 1
        if self.steps >= d.MAX_STEPS or self.clock > c.deadline:
            self.done = True
        self.trajectory.append((a, result, self.clock))
        return result

    # -- used by the scenario generator, never by agents -----------------------

    def force_fix(self, fault):
        if fault in (d.LATE_FILE, d.MISSING_FILE, d.PARTIAL_FILE, d.DUPLICATE_FILE):
            self.file, self.file_eta = d.OK, None
        elif fault == d.HOLIDAY_MISMATCH:
            self.calendar_applied = True
        elif fault == d.FORMAT_CHANGE:
            self.format_mismatch = False
        elif fault == d.STALE_FX:
            self.fx_fresh = True
        elif fault == d.EXPIRED_CREDENTIAL:
            self.cred_valid = True
        elif fault == d.UPSTREAM_OUTAGE:
            self.upstream_recover = 0
        elif fault == d.TRANSIENT_CRASH:
            self.transient = False

    def ideal_run_is_correct(self):
        self._run_job(0.0)  # u=0: a crash that has not been fixed still crashes
        return self._report_correct()


def verify(ep):
    """Independent outcome check. Reads the true state, not the agent's view."""
    c = ep.case
    in_time = ep.clock <= c.deadline
    if ep.closed and in_time:
        status = "resolved" if ep._report_correct() else "false_resolution"
    elif ep.escalated and in_time:
        stuck = ep.file in (d.ABSENT, d.PARTIAL) and ep.resend_failures >= 2 and not ep.holiday
        ok = d.LEDGER_LOCK in c.faults or stuck
        status = "escalated_ok" if ok else "escalated_unnecessary"
    else:
        status = "timeout"
    return Outcome(
        status=status,
        success=status in ("resolved", "escalated_ok"),
        minutes=ep.clock,
        steps=ep.steps,
        unnecessary=ep.unnecessary,
        harmful=ep.harmful,
    )
