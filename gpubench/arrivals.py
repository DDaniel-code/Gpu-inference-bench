"""Arrival schedules for open-loop load: when each request is due, fixed before the run starts.

The benchmark's own load is closed-loop (client.run_load): a new request is sent when an earlier one
returns, so a server that slows down is also asked less, and the time requests would have spent
waiting never shows up. Real users do not wait for each other. An open-loop run (client.run_open_loop)
sends request i at the time listed here whatever the server is doing, and measures from that time.

A schedule is a sorted list of seconds since the start of the run. All schedules are seeded, so a
run can be repeated with exactly the same arrivals.

  steady    one request every 1/rate seconds
  poisson   independent arrivals at a mean rate: gaps are exponentially distributed
  bursts    poisson at a base rate, with a higher rate for the last `burst_s` of every `period_s`
"""
from __future__ import annotations

import random


def steady(rate: float, duration_s: float) -> list[float]:
    _check(rate, duration_s)
    return [i / rate for i in range(int(round(rate * duration_s)))]


def piecewise(segments: list[tuple[float, float]], seed: int = 0) -> list[float]:
    """Poisson arrivals whose rate changes in steps. `segments` is a list of (seconds, requests per
    second). Each segment starts its own exponential gaps, which is exact because a Poisson process
    has no memory."""
    rng = random.Random(seed)
    times, start = [], 0.0
    for seconds, rate in segments:
        if seconds < 0 or rate < 0:
            raise ValueError(f"segment ({seconds}, {rate}) must not be negative")
        t = start
        while rate > 0:
            t += rng.expovariate(rate)
            if t >= start + seconds:
                break
            times.append(t)
        start += seconds
    return times


def poisson(rate: float, duration_s: float, seed: int = 0) -> list[float]:
    _check(rate, duration_s)
    return piecewise([(duration_s, rate)], seed)


def bursts(rate: float, burst_rate: float, period_s: float, burst_s: float, duration_s: float, seed: int = 0) -> list[float]:
    """Base rate, and `burst_rate` during the last `burst_s` seconds of every `period_s`. The run
    starts at the base rate, so the first burst arrives when the server is already in a steady state."""
    _check(rate, duration_s)
    if not 0 < burst_s < period_s or burst_rate < rate:
        raise ValueError("need 0 < burst_s < period_s and burst_rate >= rate")
    segments, left = [], duration_s
    while left > 0:
        calm = min(period_s - burst_s, left)
        segments.append((calm, rate))
        left -= calm
        busy = min(burst_s, left)
        segments.append((busy, burst_rate))
        left -= busy
    return piecewise(segments, seed)


def from_config(cfg: dict) -> list[float]:
    """{'pattern': 'poisson', 'rate': 8, 'duration_s': 60, 'seed': 0}, and for bursts also
    'burst_rate', 'period_s' and 'burst_s'."""
    pattern, rate, duration, seed = cfg["pattern"], float(cfg["rate"]), float(cfg["duration_s"]), int(cfg.get("seed", 0))
    if pattern == "steady":
        return steady(rate, duration)
    if pattern == "poisson":
        return poisson(rate, duration, seed)
    if pattern == "bursts":
        return bursts(rate, float(cfg["burst_rate"]), float(cfg["period_s"]), float(cfg["burst_s"]), duration, seed)
    raise ValueError(f"unknown arrival pattern {pattern!r}")


def describe(times: list[float], duration_s: float) -> dict:
    """What a schedule actually contains: a seeded random schedule rarely has exactly rate x duration arrivals."""
    per_second = [0] * (int(duration_s) + 1)
    for t in times:
        per_second[int(t)] += 1
    return {"requests": len(times), "mean_rate": round(len(times) / duration_s, 3) if duration_s else 0.0,
            "peak_rate_1s": max(per_second, default=0)}


def _check(rate: float, duration_s: float) -> None:
    if rate <= 0 or duration_s <= 0:
        raise ValueError("rate and duration_s must be positive")
