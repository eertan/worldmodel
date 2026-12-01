"""Scenario generator: sources with their own habits, a stream of cases, drift."""

import random
from dataclasses import dataclass

from . import domain as d
from .episode import Episode

BASE_WEIGHTS = {
    d.LATE_FILE: 3.0,
    d.MISSING_FILE: 1.0,
    d.PARTIAL_FILE: 1.0,
    d.DUPLICATE_FILE: 0.7,
    d.HOLIDAY_MISMATCH: 0.4,
    d.FORMAT_CHANGE: 1.0,
    d.STALE_FX: 1.0,
    d.EXPIRED_CREDENTIAL: 0.5,
    d.UPSTREAM_OUTAGE: 1.0,
    d.TRANSIENT_CRASH: 1.5,
}

# Rare but repeatable exceptions: a source behaves differently in one context.
# Each entry boosts one fault and may override source parameters.
QUIRK_MENU = (
    # Truncated file whose trailer count still matches, so the integrity check passes.
    {"boost": (d.PARTIAL_FILE, 8.0), "set": {"integrity_blind": 0.9}},
    # New file layout that the parser accepts while silently dropping rows.
    {"boost": (d.FORMAT_CHANGE, 8.0), "set": {"p_silent_format": 0.95}},
    # File arrives after the deadline: waiting is futile, asking for a resend is not.
    {"boost": (d.LATE_FILE, 6.0), "set": {"late_eta_mean": 400.0, "resend_success": 0.95}},
    # Counterparty rarely answers resend requests.
    {"boost": (d.MISSING_FILE, 6.0), "set": {"resend_success": 0.25}},
    {"boost": (d.DUPLICATE_FILE, 8.0), "set": {}},
)
CONTEXT_KEYS = ("month_end", "monday", "post_holiday")


@dataclass(frozen=True)
class Knobs:
    """Generator parameters. Results should be reported across these."""

    n_sources: int = 6
    noise: float = 1.0  # scales diagnostic misread rates
    drift_rate: float = 0.0  # chance per case that one source's habits are redrawn
    quirk_rate: float = 0.3  # chance that a (source, context) pair has a recurring exception
    unsolvable_rate: float = 0.04  # chance a case needs escalation by design
    multi_fault: tuple = (0.70, 0.22, 0.08)  # chance of 1, 2, 3 simultaneous faults
    deadline: int = 180  # minutes from case start to the report cut-off
    wide_habits: bool = False  # sources differ much more, including in how repairs behave
    cases_per_day: int = 3


# Many feeds, few incidents on each before its habits change, and sources that
# differ in how checks and repairs behave. About 50 cases per source per regime.
REALISTIC = Knobs(n_sources=60, drift_rate=0.02, wide_habits=True)
N_HABITS = len(d.FIXABLE_FAULTS) + 11


class World:
    def __init__(self, seed=0, knobs=Knobs()):
        self.knobs = knobs
        self.rng = random.Random(seed)
        self.sources = [self._new_source(i) for i in range(knobs.n_sources)]
        self.post_holiday = [False] * knobs.n_sources
        self.drift_log = []  # (case_id, source) pairs, for analysis only
        self.t = 0

    def _new_source(self, i):
        r = self.rng
        quirks = {
            key: r.choice(QUIRK_MENU) for key in CONTEXT_KEYS if r.random() < self.knobs.quirk_rate
        }
        wide = self.knobs.wide_habits
        source = {
            "id": i,
            "kind": r.choice(("bank", "processor")),
            "weights": {f: w * r.lognormvariate(0.0, 1.2 if wide else 0.6) for f, w in BASE_WEIGHTS.items()},
            "late_eta_mean": r.uniform(20, 400) if wide else r.uniform(30, 150),
            "resend_success": r.uniform(0.2, 0.98) if wide else r.uniform(0.6, 0.95),
            "resend_latency": r.uniform(30, 90),
            "p_silent_format": r.uniform(0.05, 0.95) if wide else r.uniform(0.2, 0.9),
            "integrity_blind": r.uniform(0.0, 0.6) if wide else r.uniform(0.0, 0.15),
            "transient_persist": r.uniform(0.05, 0.7) if wide else r.uniform(0.1, 0.4),
            "outage_mean": r.uniform(20, 120),
            "rerun_minutes": r.randint(15, 30),
            "quirks": quirks,
            "resend_same_bad": 0.0,
            "dedupe_harm": 0.3,
            "verify_blind": 0.0,
        }
        if wide:
            source["resend_same_bad"] = r.choice((0.0, 0.0, r.uniform(0.3, 0.9)))
            source["dedupe_harm"] = r.uniform(0.0, 0.6)
            source["verify_blind"] = r.choice((0.0, 0.0, r.uniform(0.2, 0.5)))
        return source

    @staticmethod
    def _effective(source, active):
        p = {k: v for k, v in source.items() if k not in ("weights", "quirks")}
        weights = dict(source["weights"])
        for key in active:
            quirk = source["quirks"].get(key)
            if quirk:
                fault, factor = quirk["boost"]
                weights[fault] *= factor
                p.update(quirk["set"])
        return p, weights

    def _sample_faults(self, weights):
        r = self.rng
        k = r.choices((1, 2, 3), self.knobs.multi_fault)[0]
        groups = list(d.FAULT_GROUPS)
        group_w = [sum(weights[f] for f in d.FAULT_GROUPS[g]) for g in groups]
        chosen = set()
        while len(chosen) < k:
            chosen.add(r.choices(groups, group_w)[0])
        faults = []
        for g in sorted(chosen):
            members = d.FAULT_GROUPS[g]
            faults.append(r.choices(members, [weights[f] for f in members])[0])
        if r.random() < self.knobs.unsolvable_rate:
            faults.append(d.LEDGER_LOCK)
        return tuple(sorted(faults))

    def _make_case(self, source, p, weights, faults, weekday, month_end, post_holiday):
        r, kn = self.rng, self.knobs
        total = sum(weights.values())
        habits = tuple(weights[f] / total for f in d.FIXABLE_FAULTS) + (
            p["late_eta_mean"] / 400, p["outage_mean"] / 120, p["resend_success"], p["resend_latency"] / 90,
            p["p_silent_format"], p["integrity_blind"], p["transient_persist"], p["resend_same_bad"],
            p["dedupe_harm"], p["verify_blind"], p["rerun_minutes"] / 30,
        )
        return d.Case(
            case_id=self.t,
            seed=r.getrandbits(48),
            source=source,
            source_kind=p["kind"],
            weekday=weekday,
            month_end=month_end,
            post_holiday=post_holiday,
            deadline=kn.deadline,
            faults=faults,
            late_eta=int(min(480, max(10, r.expovariate(1.0 / p["late_eta_mean"])))),
            outage_recover=int(min(300, max(5, r.expovariate(1.0 / p["outage_mean"])))),
            silent_format=r.random() < p["p_silent_format"],
            resend_success=p["resend_success"],
            resend_latency=p["resend_latency"],
            integrity_blind=p["integrity_blind"],
            transient_persist=p["transient_persist"],
            rerun_minutes=p["rerun_minutes"],
            noise=kn.noise,
            resend_same_bad=p["resend_same_bad"],
            dedupe_harm=p["dedupe_harm"],
            verify_blind=p["verify_blind"],
            habits=habits,
        )

    def next_case(self):
        r, kn = self.rng, self.knobs
        if r.random() < kn.drift_rate:
            j = r.randrange(kn.n_sources)
            self.sources[j] = self._new_source(j)
            self.drift_log.append((self.t, j))
        day = self.t // kn.cases_per_day
        weekday, month_end = day % 5, day % 21 == 20
        s = r.randrange(kn.n_sources)
        post_holiday = self.post_holiday[s]
        active = [
            key
            for key, on in (("month_end", month_end), ("monday", weekday == 0), ("post_holiday", post_holiday))
            if on
        ]
        p, weights = self._effective(self.sources[s], active)
        while True:
            case = self._make_case(s, p, weights, self._sample_faults(weights), weekday, month_end, post_holiday)
            if is_valid(case):
                break
        self.post_holiday[s] = d.HOLIDAY_MISMATCH in case.faults
        self.t += 1
        return case

    def cases(self, n):
        return [self.next_case() for _ in range(n)]


def is_valid(case):
    """Two-way check: fixing every fault yields a correct report, and leaving
    any single fault unfixed does not. Cases that need escalation must stay
    broken even with everything else fixed."""
    fixable = [f for f in case.faults if f != d.LEDGER_LOCK]

    def correct_after(fixes):
        ep = Episode(case)
        ep.reset()
        for f in fixes:
            ep.force_fix(f)
        return ep.ideal_run_is_correct()

    if d.LEDGER_LOCK in case.faults:
        return not correct_after(fixable)
    if not correct_after(fixable):
        return False
    return all(not correct_after([f for f in fixable if f != skip]) for skip in fixable)
