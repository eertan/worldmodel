"""Domain contract for the nightly settlement pipeline: actions, faults, cases.

The pipeline ingests one settlement file per source (a bank or a payment
processor), posts it to the ledger, reconciles, and produces a report.
A case starts when that report is missing or has been flagged as wrong.
"""

from dataclasses import dataclass
from enum import IntEnum


class Act(IntEnum):
    # Diagnostics: change what the agent knows, not the world.
    CHECK_FILE_ARRIVAL = 0
    CHECK_FILE_INTEGRITY = 1
    INSPECT_SCHEMA = 2
    CHECK_FX_FEED = 3
    CHECK_CREDENTIALS = 4
    CHECK_UPSTREAM = 5
    READ_JOB_LOG = 6
    CHECK_CALENDAR = 7
    VERIFY_OUTPUT = 8
    # Repairs: change the world.
    RERUN_JOB = 9
    REQUEST_RESEND = 10
    UPDATE_MAPPING = 11
    REFRESH_FX = 12
    ROTATE_CREDENTIAL = 13
    DEDUPE_FILE = 14
    APPLY_HOLIDAY_CALENDAR = 15
    # Other.
    WAIT_15 = 16
    WAIT_60 = 17
    ESCALATE = 18
    CLOSE_CASE = 19


DIAGNOSTICS = frozenset(a for a in Act if a <= Act.VERIFY_OUTPUT)
REPAIRS = frozenset(a for a in Act if Act.RERUN_JOB <= a <= Act.APPLY_HOLIDAY_CALENDAR)
TERMINAL = frozenset({Act.ESCALATE, Act.CLOSE_CASE})
# Repairs a deployment would route through an approval gate.
NEEDS_APPROVAL = frozenset(
    {Act.UPDATE_MAPPING, Act.ROTATE_CREDENTIAL, Act.DEDUPE_FILE, Act.APPLY_HOLIDAY_CALENDAR}
)

# Fixed durations in minutes. RERUN_JOB and REQUEST_RESEND depend on the source.
MINUTES = {
    Act.CHECK_FILE_ARRIVAL: 2,
    Act.CHECK_FILE_INTEGRITY: 5,
    Act.INSPECT_SCHEMA: 8,
    Act.CHECK_FX_FEED: 3,
    Act.CHECK_CREDENTIALS: 3,
    Act.CHECK_UPSTREAM: 2,
    Act.READ_JOB_LOG: 4,
    Act.CHECK_CALENDAR: 2,
    Act.VERIFY_OUTPUT: 6,
    Act.UPDATE_MAPPING: 25,
    Act.REFRESH_FX: 5,
    Act.ROTATE_CREDENTIAL: 30,
    Act.DEDUPE_FILE: 10,
    Act.APPLY_HOLIDAY_CALENDAR: 5,
    Act.WAIT_15: 15,
    Act.WAIT_60: 60,
    Act.ESCALATE: 0,
    Act.CLOSE_CASE: 0,
}

# Chance that a diagnostic misreads, before scaling by the noise knob.
BASE_ERROR = {
    Act.CHECK_FILE_ARRIVAL: 0.01,
    Act.CHECK_FILE_INTEGRITY: 0.04,
    Act.INSPECT_SCHEMA: 0.03,
    Act.CHECK_FX_FEED: 0.03,
    Act.CHECK_CREDENTIALS: 0.01,
    Act.CHECK_UPSTREAM: 0.10,  # status pages lag
    Act.READ_JOB_LOG: 0.06,
    Act.VERIFY_OUTPUT: 0.03,
}

# Faults. At most one per group is injected into a case.
LATE_FILE = "late_file"
MISSING_FILE = "missing_file"
PARTIAL_FILE = "partial_file"
DUPLICATE_FILE = "duplicate_file"
HOLIDAY_MISMATCH = "holiday_mismatch"
FORMAT_CHANGE = "format_change"
STALE_FX = "stale_fx"
EXPIRED_CREDENTIAL = "expired_credential"
UPSTREAM_OUTAGE = "upstream_outage"
TRANSIENT_CRASH = "transient_crash"
LEDGER_LOCK = "ledger_lock"  # not fixable by the agent: the right move is to escalate

FAULT_GROUPS = {
    "delivery": (LATE_FILE, MISSING_FILE, PARTIAL_FILE, DUPLICATE_FILE, HOLIDAY_MISMATCH),
    "format": (FORMAT_CHANGE,),
    "refdata": (STALE_FX,),
    "access": (EXPIRED_CREDENTIAL,),
    "infra": (UPSTREAM_OUTAGE, TRANSIENT_CRASH),
}
FIXABLE_FAULTS = tuple(f for group in FAULT_GROUPS.values() for f in group)

# File states.
ABSENT, OK, PARTIAL, DUPLICATE = "absent", "ok", "partial", "duplicate"

MAX_STEPS = 30


@dataclass(frozen=True)
class Case:
    """One incident. Self-contained, so it can be replayed any number of times.

    `faults` and the parameters below it are hidden from agents; they see only
    `context()`.
    """

    case_id: int
    seed: int
    source: int
    source_kind: str
    weekday: int
    month_end: bool
    post_holiday: bool
    deadline: int
    # Hidden.
    faults: tuple
    late_eta: int
    outage_recover: int
    silent_format: bool
    resend_success: float
    resend_latency: float
    integrity_blind: float
    transient_persist: float
    rerun_minutes: int
    noise: float
    resend_same_bad: float = 0.0  # chance a resend returns a file with the same defect
    dedupe_harm: float = 0.3  # chance that deduping a clean file drops legitimate rows
    verify_blind: float = 0.0  # extra chance the control-total check misses bad data
    habits: tuple = ()  # the source's current parameters, for upper-bound experiments only

    def context(self):
        return {
            "case_id": self.case_id,
            "source": self.source,
            "source_kind": self.source_kind,
            "weekday": self.weekday,
            "month_end": self.month_end,
            "post_holiday": self.post_holiday,
            "deadline": self.deadline,
        }
