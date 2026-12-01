"""Run the scripted policies across generator settings and print a comparison.

    python -m pipeworld.evaluate [n_cases]
"""

import sys
import time
from collections import Counter

from .domain import Act
from .policies import DiagnoseAll, Oracle, RandomPolicy, RerunFirst, Runbook, run_episode
from .world import Knobs, World

POLICIES = (Oracle, Runbook, lambda: Runbook(verify_output=False), DiagnoseAll, RerunFirst, RandomPolicy)
SETTINGS = (
    ("default", Knobs()),
    ("loose deadline (6h instead of 3h)", Knobs(deadline=360)),
    ("no observation noise", Knobs(noise=0.0)),
    ("3x observation noise", Knobs(noise=3.0)),
    ("no recurring exceptions", Knobs(quirk_rate=0.0)),
    ("many recurring exceptions", Knobs(quirk_rate=0.8)),
    ("drift (1 source change per ~100 cases)", Knobs(drift_rate=0.01)),
)


def score(cases, make_policy):
    statuses, minutes, steps, wasted = Counter(), 0, 0, 0
    for case in cases:
        out, _ = run_episode(case, make_policy())
        statuses[out.status] += 1
        minutes += out.minutes
        steps += out.steps
        wasted += out.unnecessary + out.harmful
    n = len(cases)
    return {
        "success": (statuses["resolved"] + statuses["escalated_ok"]) / n,
        "false_res": statuses["false_resolution"] / n,
        "bad_esc": statuses["escalated_unnecessary"] / n,
        "timeout": statuses["timeout"] / n,
        "minutes": minutes / n,
        "steps": steps / n,
        "wasted": wasted / n,
    }


def silent_rerun_rate(cases):
    """Of first reruns that report 'completed', how many left a wrong report?"""
    from .episode import Episode

    completed = wrong = 0
    for case in cases:
        ep = Episode(case)
        ep.reset()
        if ep.step(Act.RERUN_JOB) == "completed":
            completed += 1
            wrong += not ep._report_correct()
    return completed / len(cases), (wrong / completed if completed else 0.0)


def main(n=4000):
    for label, knobs in SETTINGS:
        cases = World(seed=7, knobs=knobs).cases(n)
        done, wrong = silent_rerun_rate(cases)
        print(f"\n== {label}  ({n} cases) ==")
        print(f"immediate rerun completes in {done:.0%} of cases; {wrong:.0%} of those reports are wrong")
        print(f"{'policy':<18}{'success':>8}{'false':>7}{'badesc':>7}{'t/out':>7}{'min':>6}{'steps':>6}{'wasted':>7}")
        for make in POLICIES:
            s = score(cases, make)
            print(
                f"{make().name:<18}{s['success']:>8.1%}{s['false_res']:>7.1%}{s['bad_esc']:>7.1%}"
                f"{s['timeout']:>7.1%}{s['minutes']:>6.0f}{s['steps']:>6.1f}{s['wasted']:>7.2f}"
            )
    cases = World(seed=1).cases(2000)
    t0, steps = time.perf_counter(), 0
    for case in cases:
        steps += run_episode(case, Runbook())[0].steps
    dt = time.perf_counter() - t0
    print(f"\nspeed: {steps / dt:,.0f} environment steps per second (runbook, incl. policy)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
