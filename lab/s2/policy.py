"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    cap = max(obs.capacity, 1e-9)                 # tasks/s one ready worker clears
    current = obs.ready + obs.starting

    # 1. Demand rate. We cannot see arrivals, but over the last interval
    #    arrivals ≈ served + growth of the queue. Smooth it so noise does not flap.
    prev_wait = mem.get("prev_wait", obs.waiting)
    lam_now = max(0.0, obs.running + (obs.waiting - prev_wait) / DECIDE_EVERY)
    lam = mem["lam"] = 0.5 * lam_now + 0.5 * mem.get("lam", lam_now)
    mem["prev_wait"] = obs.waiting

    # 2. Backlog. Clear it within a horizon; a new worker only helps after cold_s,
    #    so the horizon is at least one cold start (no point planning to clear faster).
    horizon = max(DECIDE_EVERY * 2, obs.cold_s)
    need = lam / cap + obs.waiting / (cap * horizon)

    # 3. Starting workers are already counted in `current`, so they are not ordered twice.
    desired = math.ceil(need * 1.1)               # 10 % headroom against Poisson noise

    # 4. Scale down slowly: only to the max recommendation of the last window,
    #    with the window ≥ one cold start, so a short dip does not cost a new cold start.
    window = max(15.0, obs.cold_s)
    hist = [(t, d) for t, d in mem.get("recs", []) if obs.t - t <= window] + [(obs.t, desired)]
    mem["recs"] = hist
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
