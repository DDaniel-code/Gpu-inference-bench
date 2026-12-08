"""Run open-loop load against a server and say what the callers experienced.

    python -m gpubench.openloop --base-url http://127.0.0.1:8011 --model stub \\
        --pattern poisson --rate 8 --duration 30 --prompt short --out /tmp/openloop

Requests are due at times fixed before the run (gpubench/arrivals.py) and are sent then, whether or
not the server keeps up. Latency is counted from the due time. The command writes requests.jsonl
(one record per request) and summary.json, and prints the summary.

What to read in the summary:
  offered and completed rate   a server that keeps up completes what is offered
  ttft_from_due_s, e2e_from_due_s   what a caller waited, including any queue
  ttft_from_send_s             the same without the wait before sending; equal unless the client was capped
  backlog_at_end               requests still unanswered when the last one was due: above the number
                               in flight at steady state, the server was falling behind
  send_delay_s                 how late a request left this client. Near zero unless the client's
                               limit on open requests was reached (see peak_in_flight, backlog_peak)
  timeouts, dropped, other_errors   the three ways a request ends without an answer, counted apart

The load is bounded on purpose. At most --max-in-flight requests are open; further ones wait in the
client (backlog_peak says how many at most), and when --max-backlog of them are waiting, the next
one that is due is dropped and counted. Against a server that has stopped, an unbounded open loop
would open connections until the machine it runs on fails, and the run would measure that instead.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from . import arrivals as arrival_patterns
from . import prompts
from .client import RequestResult, RequestSpec, run_open_loop


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks, as in scripts/verify_summary.py."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def spread(values: list[float]) -> dict:
    out = {name: percentile(values, q) for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))}
    out["max"] = max(values) if values else None
    return {k: None if v is None else round(v, 4) for k, v in out.items()}


def summarize(results: list[RequestResult], duration_s: float, wall_s: float, slo_ttft_s: float | None = None,
              backlog_peak: int | None = None) -> dict:
    """`duration_s` is the length of the arrival schedule, `wall_s` the time until the last answer.
    `backlog_peak` comes from the client (run_open_loop's stats)."""
    ok = [r for r in results if r.ok]
    sent = [r for r in results if not r.dropped]
    ends = [r.t_start + (r.e2e_s or 0.0) for r in sent]
    # the largest number of requests open at the same time, from the send and end times
    events = sorted([(r.t_start, 1) for r in sent] + [(t, -1) for t in ends])
    open_now = peak = 0
    for _, step in events:
        open_now += step
        peak = max(peak, open_now)
    outcomes = [r.outcome for r in results]
    out = {
        "requests": len(results), "ok": len(ok), "errors": len(results) - len(ok),
        # the three ways not to get an answer, counted apart: they mean different things
        "timeouts": outcomes.count("timeout"), "dropped": outcomes.count("dropped"), "other_errors": outcomes.count("error"),
        "first_error": next((r.error for r in results if not r.ok), None),
        "duration_s": round(duration_s, 3), "wall_s": round(wall_s, 3),
        "offered_rate": round(len(results) / duration_s, 3) if duration_s else None,
        "completed_rate": round(len(ok) / wall_s, 3) if wall_s else None,
        "output_tok_s": round(sum(r.completion_tokens or 0 for r in ok) / wall_s, 2) if wall_s else None,
        "ttft_from_due_s": spread([r.ttft_from_due_s for r in ok]),
        "e2e_from_due_s": spread([r.e2e_from_due_s for r in ok]),
        "ttft_from_send_s": spread([r.ttft_s for r in ok]),
        "send_delay_s": spread([r.send_delay_s for r in sent]),
        "peak_in_flight": peak,
        "backlog_peak": backlog_peak,
        "backlog_at_end": sum(1 for r, end in zip(sent, ends) if r.t_due is not None and r.t_due <= duration_s < end),
        "drain_s": round(max(0.0, wall_s - duration_s), 3),
    }
    if slo_ttft_s is not None:
        # a failed request did not meet the objective either
        met = sum(1 for r in ok if r.ttft_from_due_s <= slo_ttft_s)
        out["slo"] = {"ttft_from_due_s": slo_ttft_s, "met": met, "share": round(met / len(results), 4) if results else None}
    return out


def specs_for(label: str, n: int, output_tokens: int) -> list[RequestSpec]:
    """The benchmark's own prompts, reused in order when a run needs more than the pool holds."""
    return [RequestSpec(prompts.prompt_id(label, i % prompts.MEASURE_POOL), prompts.messages(label, i % prompts.MEASURE_POOL),
                        max_tokens=output_tokens, min_tokens=output_tokens) for i in range(n)]


def run(base_url: str, model: str, schedule: dict, prompt: str = "short", output_tokens: int = 128,
        request_timeout_s: float = 120.0, max_in_flight: int | None = 256, max_backlog: int | None = 1024,
        slo_ttft_s: float | None = None, out: Path | None = None) -> dict:
    times = arrival_patterns.from_config(schedule)
    duration = float(schedule["duration_s"])
    t_unix = time.time()
    stats: dict = {}
    results, wall = asyncio.run(run_open_loop(base_url, model, specs_for(prompt, len(times), output_tokens), times,
                                              request_timeout_s, max_in_flight, max_backlog, stats))
    summary = {"schedule": {**schedule, **arrival_patterns.describe(times, duration)}, "prompt": prompt,
               "output_tokens": output_tokens, "model": model, "started_unix": round(t_unix, 3),
               "limits": {"request_timeout_s": request_timeout_s, "max_in_flight": max_in_flight, "max_backlog": max_backlog},
               **summarize(results, duration, wall, slo_ttft_s, stats["backlog_peak"])}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "requests.jsonl").write_text("".join(json.dumps(r.to_record()) + "\n" for r in results))
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="model name the server lists at /v1/models")
    ap.add_argument("--pattern", choices=["steady", "poisson", "bursts"], default="poisson")
    ap.add_argument("--rate", type=float, required=True, help="requests per second (the base rate for bursts)")
    ap.add_argument("--duration", type=float, required=True, help="seconds of arrivals")
    ap.add_argument("--burst-rate", type=float, help="bursts: requests per second during a burst")
    ap.add_argument("--period", type=float, help="bursts: seconds from one burst to the next")
    ap.add_argument("--burst-len", type=float, help="bursts: seconds a burst lasts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", choices=list(prompts.PASSAGE_CHARS), default="short")
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds a request may take after it was sent")
    ap.add_argument("--max-in-flight", type=int, default=256, help="most requests this client keeps open; 0: no limit")
    ap.add_argument("--max-backlog", type=int, default=1024,
                    help="most requests that may wait in this client for a free slot; one that is due beyond that is dropped and counted")
    ap.add_argument("--slo-ttft", type=float, default=None, help="objective for the first token, seconds from the due time")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    schedule = {"pattern": args.pattern, "rate": args.rate, "duration_s": args.duration, "seed": args.seed}
    if args.pattern == "bursts":
        if None in (args.burst_rate, args.period, args.burst_len):
            ap.error("--pattern bursts needs --burst-rate, --period and --burst-len")
        schedule.update(burst_rate=args.burst_rate, period_s=args.period, burst_s=args.burst_len)
    summary = run(args.base_url, args.model, schedule, args.prompt, args.output_tokens, args.timeout,
                  args.max_in_flight or None, args.max_backlog, args.slo_ttft, args.out)
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
