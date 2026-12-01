"""The agent's belief state as a typed feature vector, and the objective.

A belief holds only what an agent can observe: the case context, the clock,
and for every action how often it was taken, what it last returned, and how
many steps ago. `advance` is the belief update; it works on many rows at once
so a planner can roll thousands of imagined futures forward together.
"""

import numpy as np

from .domain import MAX_STEPS, Act

RESULTS = {
    Act.CHECK_FILE_ARRIVAL: ("present", "absent"),
    Act.CHECK_FILE_INTEGRITY: ("ok", "short", "oversize", "na"),
    Act.INSPECT_SCHEMA: ("match", "mismatch", "na"),
    Act.CHECK_FX_FEED: ("fresh", "stale"),
    Act.CHECK_CREDENTIALS: ("valid", "expired"),
    Act.CHECK_UPSTREAM: ("up", "down"),
    Act.READ_JOB_LOG: (
        "lock_error", "connection_error", "auth_error", "no_input", "crash",
        "parse_error", "parse_warnings", "clean", "unreadable",
    ),
    Act.CHECK_CALENDAR: ("business_day", "holiday"),
    Act.VERIFY_OUTPUT: ("missing", "controls_ok", "controls_mismatch"),
    Act.RERUN_JOB: ("completed", "failed"),
    Act.REQUEST_RESEND: ("received", "no_response"),
    Act.UPDATE_MAPPING: ("applied",),
    Act.REFRESH_FX: ("refreshed", "still_stale"),
    Act.ROTATE_CREDENTIAL: ("rotated",),
    Act.DEDUPE_FILE: ("deduped", "na"),
    Act.APPLY_HOLIDAY_CALENDAR: ("applied",),
    Act.WAIT_15: ("waited",),
    Act.WAIT_60: ("waited",),
    Act.ESCALATE: ("escalated",),
    Act.CLOSE_CASE: ("closed",),
}
RESULT_INDEX = {a: {r: i for i, r in enumerate(rs)} for a, rs in RESULTS.items()}
WORKING = [a for a in Act if a not in (Act.ESCALATE, Act.CLOSE_CASE)]

N_ACT = len(Act)
SOURCE, KIND, WEEKDAY, MONTH_END, POST_HOLIDAY, SYMPTOM, CLOCK, STEPS = range(8)
_BASE = 8
COUNT = np.array([_BASE + 3 * a for a in range(N_ACT)])
LAST = COUNT + 1  # 0 = never taken, otherwise 1 + index into RESULTS[action]
SINCE = COUNT + 2  # steps since the action was last taken; NEVER if not taken
NEVER = 40
N_FEATURES = _BASE + 3 * N_ACT
CATEGORICAL = [SOURCE] + [int(i) for i in LAST]
FEATURE_NAMES = ["source", "kind", "weekday", "month_end", "post_holiday", "symptom", "clock", "steps"] + [
    f"{a.name.lower()}_{part}" for a in Act for part in ("count", "last", "since")
]


def initial(ctx, extra=()):
    """`extra` values are appended after the standard features and carried
    along unchanged; used to hand a model privileged information in
    upper-bound experiments."""
    b = np.zeros(N_FEATURES + len(extra), dtype=np.float32)
    b[N_FEATURES:] = extra
    b[SOURCE] = ctx["source"]
    b[KIND] = ctx["source_kind"] == "processor"
    b[WEEKDAY] = ctx["weekday"]
    b[MONTH_END] = ctx["month_end"]
    b[POST_HOLIDAY] = ctx["post_holiday"]
    b[SYMPTOM] = ctx["symptom"] == "report_flagged"
    b[SINCE] = NEVER
    return b


def advance(B, action, result_index, minutes):
    """Belief update, in place, for a 2-D array of beliefs that all took
    `action` and saw the same result. `minutes` may be a scalar or per row."""
    since = B[:, SINCE]
    since[since < NEVER] += 1
    B[:, SINCE] = since
    B[:, COUNT[action]] += 1
    B[:, LAST[action]] = result_index + 1
    B[:, SINCE[action]] = 0
    B[:, CLOCK] += minutes
    B[:, STEPS] += 1
    return B


def out_of_time(B, deadline):
    return (B[:, CLOCK] > deadline) | (B[:, STEPS] >= MAX_STEPS)


# Objective, fixed before any model was evaluated. A false resolution is worse
# than failing openly; an unnecessary escalation hands a fixable case to a human.
U_RESOLVED = 1.0
U_ESCALATED_OK = 1.0
U_ESCALATED_UNNECESSARY = 0.0
U_TIMEOUT = -0.5
U_FALSE_RESOLUTION = -1.0
TIME_WEIGHT = 0.1  # utility lost for using the whole time allowance

_BY_STATUS = {
    "resolved": U_RESOLVED,
    "escalated_ok": U_ESCALATED_OK,
    "escalated_unnecessary": U_ESCALATED_UNNECESSARY,
    "timeout": U_TIMEOUT,
    "false_resolution": U_FALSE_RESOLUTION,
}


def utility(outcome, deadline):
    return _BY_STATUS[outcome.status] - TIME_WEIGHT * min(outcome.minutes, deadline) / deadline
