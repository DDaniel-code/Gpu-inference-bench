"""Open-loop load: arrivals are what was asked for, requests leave on time, and waiting is not hidden.

Times on a busy test machine can only be longer than what the stub server slept, never shorter, so
lower bounds are tight and upper bounds are wide.
"""
import asyncio
import json
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from gpubench import arrivals, openloop
from gpubench.client import RequestResult, run_load, run_open_loop

ROOT = Path(__file__).resolve().parent.parent
N_OUT = 10
SERVICE = 0.10 + (N_OUT - 1) * 0.01          # what one request takes on the stub started by `limited`: 0.19 s


# ---------- schedules ----------

def test_schedules_repeat_with_the_seed():
    a, b, c = arrivals.poisson(5, 60, seed=1), arrivals.poisson(5, 60, seed=1), arrivals.poisson(5, 60, seed=2)
    assert a == b and a != c
    assert a == sorted(a) and 0 <= a[0] and a[-1] < 60


def test_poisson_has_the_rate_and_the_irregularity_of_independent_arrivals():
    times = arrivals.poisson(200, 50, seed=3)
    # 10,000 expected, standard deviation 100
    assert abs(len(times) - 10_000) < 400
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert statistics.mean(gaps) == pytest.approx(1 / 200, rel=0.05)
    # exponential gaps: standard deviation equals the mean (evenly spaced arrivals would give 0)
    assert statistics.pstdev(gaps) / statistics.mean(gaps) == pytest.approx(1.0, abs=0.06)


def test_steady_is_evenly_spaced():
    assert arrivals.steady(4, 2) == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]


def test_bursts_come_at_the_end_of_every_period():
    times = arrivals.bursts(rate=10, burst_rate=100, period_s=10, burst_s=2, duration_s=200, seed=4)
    in_burst = sum(1 for t in times if t % 10 >= 8)
    calm = len(times) - in_burst
    # 20 periods: 160 calm seconds at 10 per second, 40 burst seconds at 100 per second
    assert calm == pytest.approx(1600, rel=0.12) and in_burst == pytest.approx(4000, rel=0.08)
    assert times[0] < 8                                                  # the run starts at the base rate
    d = arrivals.describe(times, 200)
    assert d["requests"] == len(times) and d["peak_rate_1s"] > 70 and d["mean_rate"] == pytest.approx(28, rel=0.1)


def test_schedule_from_a_config_and_bad_input():
    cfg = {"pattern": "bursts", "rate": 2, "burst_rate": 20, "period_s": 5, "burst_s": 1, "duration_s": 30, "seed": 7}
    assert arrivals.from_config(cfg) == arrivals.bursts(2, 20, 5, 1, 30, seed=7)
    assert arrivals.from_config({"pattern": "steady", "rate": 2, "duration_s": 1}) == [0.0, 0.5]
    for bad in ({"pattern": "poisson", "rate": 0, "duration_s": 5}, {"pattern": "uniform", "rate": 1, "duration_s": 5},
                {"pattern": "bursts", "rate": 5, "burst_rate": 2, "period_s": 5, "burst_s": 1, "duration_s": 5},
                {"pattern": "bursts", "rate": 5, "burst_rate": 9, "period_s": 5, "burst_s": 5, "duration_s": 5}):
        with pytest.raises(ValueError):
            arrivals.from_config(bad)


# ---------- the client ----------

def stats(url: str) -> dict:
    return json.load(urllib.request.urlopen(f"{url}/stats"))


@pytest.fixture
def limited(stub):
    """A stub that serves two requests at a time, 0.19 s each: at most about 10.5 requests per second."""
    return stub("--ttft-base=0.10", "--token-interval=0.01", "--max-concurrent=2")


def test_requests_leave_when_they_are_due_not_when_the_server_is_free(stub):
    url = stub("--ttft-base=0.5", "--token-interval=0.001")
    times = arrivals.steady(20, 1.0)
    results, wall = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", len(times), N_OUT), times))
    assert len(results) == 20 and all(r.ok for r in results)
    assert [r.t_due for r in results] == times
    for r in results:
        assert -0.001 <= r.send_delay_s < 0.25                           # sent at the due time, never before it
    assert statistics.median(r.send_delay_s for r in results) < 0.05
    # one at a time these requests would take 20 x 0.5 s; in open loop the last one is due at 0.95 s
    assert 0.95 + 0.5 <= wall < 4.0
    assert stats(url)["max_active"] >= 6                                 # ten are open at once when nothing is late


def test_waiting_is_counted_in_open_loop_and_hidden_in_closed_loop(limited):
    specs = openloop.specs_for("short", 40, N_OUT)
    # closed loop with two workers: the server is never asked for more than it can do (a next request
    # can arrive in the instant before the server has freed the slot of the one that just ended)
    closed, _ = asyncio.run(run_load(limited, "stub", specs, concurrency=2))
    assert all(r.ok for r in closed) and stats(limited)["max_waiting"] <= 2
    urllib.request.urlopen(urllib.request.Request(f"{limited}/stats/reset", method="POST"))
    closed_p95 = openloop.percentile([r.e2e_s for r in closed], 0.95)
    assert SERVICE - 0.005 <= closed_p95 < SERVICE + 0.4

    # open loop at 20 requests per second, about twice what the server can do
    times = arrivals.steady(20, 2.0)
    opened, wall = asyncio.run(run_open_loop(limited, "stub", specs, times))
    assert all(r.ok for r in opened) and stats(limited)["max_waiting"] >= 10
    from_due = [r.e2e_from_due_s for r in opened]
    # 40 requests at two per 0.19 s take 3.8 s; the last one was due at 1.95 s
    assert from_due[-1] >= 40 / 2 * SERVICE - 1.95 - 0.02
    assert openloop.percentile(from_due, 0.95) > 4 * closed_p95
    assert statistics.median(from_due[20:]) > statistics.median(from_due[:20]) + 0.3   # and the wait keeps growing
    assert wall >= 40 / 2 * SERVICE - 0.02

    s = openloop.summarize(opened, 2.0, wall, slo_ttft_s=0.5)
    assert s["offered_rate"] == 20.0 and s["completed_rate"] < 12.5
    assert s["backlog_at_end"] >= 10 and s["drain_s"] >= 1.5
    assert s["slo"]["met"] < 20 and s["slo"]["share"] == s["slo"]["met"] / 40
    assert s["e2e_from_due_s"]["p95"] == pytest.approx(openloop.percentile(from_due, 0.95), abs=1e-3)


def test_a_server_that_keeps_up_shows_no_wait(limited):
    times = arrivals.poisson(4, 4.0, seed=5)
    results, wall = asyncio.run(run_open_loop(limited, "stub", openloop.specs_for("short", len(times), N_OUT), times))
    s = openloop.summarize(results, 4.0, wall)
    assert s["errors"] == 0 and s["backlog_at_end"] <= 2
    assert SERVICE - 0.005 <= s["e2e_from_due_s"]["p50"] < SERVICE + 0.25
    assert s["send_delay_s"]["p95"] < 0.1


def test_a_cap_in_the_client_moves_the_wait_but_does_not_hide_it(stub):
    url = stub("--ttft-base=0.10", "--token-interval=0.01")              # the server itself has no limit
    times = arrivals.steady(20, 1.0)
    results, _ = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", 20, N_OUT), times, max_in_flight=2))
    assert stats(url)["max_active"] <= 2
    last = results[-1]
    assert last.ttft_s < 0.10 + 0.3                                      # measured from the send it looks fine
    # nine pairs are served before the last request gets a slot; it was due at 0.95 s
    assert last.send_delay_s >= 9 * SERVICE - 0.95 - 0.02                # the request waited in the client
    assert last.ttft_from_due_s == pytest.approx(last.send_delay_s + last.ttft_s)
    assert last.e2e_from_due_s >= 20 / 2 * SERVICE - 0.95 - 0.02


def test_the_backlog_is_bounded_and_what_was_dropped_is_counted(stub):
    """A server far too slow for the load: the client keeps 2 requests open, lets 3 wait, and drops the rest."""
    url = stub("--ttft-base=0.3", "--token-interval=0.001")
    times = arrivals.steady(100, 0.4)                                    # 40 requests in 0.4 s, each takes 0.3 s
    told: dict = {}
    results, wall = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", 40, N_OUT), times,
                                              max_in_flight=2, max_backlog=3, stats=told))
    s = openloop.summarize(results, 0.4, wall, backlog_peak=told["backlog_peak"])
    assert stats(url)["max_active"] <= 2 and s["peak_in_flight"] == 2 and s["backlog_peak"] == told["backlog_peak"] == 3
    assert s["dropped"] == told["dropped"] > 25 and s["ok"] + s["dropped"] == s["requests"] == 40
    assert s["timeouts"] == s["other_errors"] == 0 and s["errors"] == s["dropped"]
    assert s["backlog_at_end"] <= 2 + 3                                  # what is still owed at the end is bounded too
    lost = [r for r in results if r.dropped]
    assert all(not r.ok and r.e2e_s is None and r.outcome == "dropped" and "dropped" in r.error for r in lost)
    assert lost[0].to_record()["outcome"] == "dropped"
    # a dropped request never reached the server
    metrics = urllib.request.urlopen(f"{url}/metrics").read().decode()
    served = next(float(line.split()[-1]) for line in metrics.splitlines() if line.startswith("vllm:request_success_total"))
    assert served == s["ok"]
    # the first requests were sent on time, the ones that waited show it
    assert results[0].send_delay_s < 0.05 and max(r.send_delay_s for r in results if r.ok) > 0.2


def test_no_backlog_at_all_sheds_at_once(stub):
    url = stub("--ttft-base=0.2", "--token-interval=0.001")
    told: dict = {}
    results, _ = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", 10, N_OUT), arrivals.steady(100, 0.1),
                                           max_in_flight=3, max_backlog=0, stats=told))
    assert [r.outcome for r in results] == ["ok"] * 3 + ["dropped"] * 7 and told == {"backlog_peak": 0, "dropped": 7}


def test_timeouts_are_counted_apart_from_other_errors(stub):
    url = stub("--ttft-base=1.0", "--token-interval=0.001")
    results, wall = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", 6, N_OUT), arrivals.steady(20, 0.3),
                                              request_timeout_s=0.25))
    s = openloop.summarize(results, 0.3, wall)
    assert (s["timeouts"], s["dropped"], s["other_errors"], s["ok"]) == (6, 0, 0, 0) and s["backlog_peak"] is None
    assert all(r.timed_out and r.outcome == "timeout" and 0.2 < r.e2e_s < 0.6 for r in results)
    refused, wall = asyncio.run(run_open_loop("http://127.0.0.1:9", "stub", openloop.specs_for("short", 3, N_OUT), [0.0, 0.01, 0.02]))
    s = openloop.summarize(refused, 0.02, wall)
    assert (s["timeouts"], s["dropped"], s["other_errors"]) == (0, 0, 3)


def test_errors_and_mismatched_input(stub):
    url = stub("--fail-over-chars=5000")
    times = arrivals.steady(10, 0.5)
    results, wall = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("medium", len(times), N_OUT), times))
    s = openloop.summarize(results, 0.5, wall, slo_ttft_s=1.0)
    assert s["ok"] == 0 and s["errors"] == s["other_errors"] == 5 and "HTTP 500" in s["first_error"]
    assert s["slo"]["share"] == 0.0 and s["ttft_from_due_s"]["p50"] is None
    with pytest.raises(ValueError):
        asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", 3, N_OUT), [0.0, 0.1]))


def test_closed_loop_records_keep_their_fields():
    closed = RequestResult(prompt_id="short-000", ok=True, t_start=1.0, ttft_s=0.1, e2e_s=0.5).to_record()
    assert not {"t_due", "send_delay_s", "ttft_from_due_s", "e2e_from_due_s"} & set(closed)
    opened = RequestResult(prompt_id="short-000", ok=True, t_start=1.25, ttft_s=0.1, e2e_s=0.5, t_due=1.0).to_record()
    assert (opened["t_due"], opened["send_delay_s"], opened["ttft_from_due_s"], opened["e2e_from_due_s"]) == (1.0, 0.25, 0.35, 0.75)
    assert set(opened) - set(closed) == {"t_due", "send_delay_s", "ttft_from_due_s", "e2e_from_due_s", "outcome"}
    assert opened["outcome"] == "ok" and not {"timed_out", "dropped"} & (set(opened) | set(closed))


def test_command_line_writes_requests_and_summary(stub, tmp_path):
    url = stub("--ttft-base=0.02", "--token-interval=0.002")
    done = subprocess.run([sys.executable, "-m", "gpubench.openloop", "--base-url", url, "--model", "stub", "--pattern", "bursts",
                           "--rate", "5", "--burst-rate", "40", "--period", "1", "--burst-len", "0.25", "--duration", "2",
                           "--output-tokens", "8", "--slo-ttft", "0.5", "--out", str(tmp_path / "run")],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    records = [json.loads(line) for line in (tmp_path / "run" / "requests.jsonl").read_text().splitlines()]
    assert summary == json.loads(done.stdout)
    assert len(records) == summary["requests"] == summary["schedule"]["requests"] == summary["ok"] > 5
    assert summary["schedule"]["pattern"] == "bursts" and summary["slo"]["share"] > 0.9
    assert summary["limits"] == {"request_timeout_s": 120.0, "max_in_flight": 256, "max_backlog": 1024}
    assert (summary["timeouts"], summary["dropped"], summary["other_errors"], summary["backlog_peak"]) == (0, 0, 0, 0)
    assert all(r["outcome"] == "ok" for r in records)
    assert all(r["completion_tokens"] == 8 and r["t_due"] <= r["t_start"] + 0.001 for r in records)
