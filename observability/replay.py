"""Turn the records of a benchmark stage into a series the rules can judge.

The benchmark runs of December 2026 were made before the collector existed, but they hold enough to
rebuild two of its signals: the GPU samples (every 0.5 s) and, from the load generator's records,
how many requests were open at each of those moments. That is what the rule GpuIdleWithWork needs,
so the rule can be checked against the stall that was really recorded
(incidents/2026-12-04-server-stalls.md) and against the runs that had none.

    python -m observability.replay results/raw/_disturbed/h200/hermes3-llama3.1-8b__vllm --gpu-dir results/raw/h200
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gpubench.stalls import gpu_samples, read_jsonl

from . import rules


def series_from_stage(stage_dir: Path, samples: list[dict]) -> list[dict]:
    """One row per GPU sample between the first and the last timed repeat of the stage."""
    repeats = {(r["prompt"], r["concurrency"], r["repeat"]): r for r in read_jsonl(stage_dir / "repeats.jsonl")}
    events = []
    for q in read_jsonl(stage_dir / "requests.jsonl"):
        start = repeats[(q["prompt"], q["concurrency"], q["repeat"])]["t_start_unix"] + q["t_start"]
        events += [(start, 1), (start + (q["e2e_s"] or 0.0), -1)]
    events.sort()
    t0, t1 = min(r["t_start_unix"] for r in repeats.values()), max(r["t_end_unix"] for r in repeats.values())
    rows, i, open_now = [], 0, 0
    for s in samples:
        if not t0 <= s["unix_time"] <= t1:
            continue
        while i < len(events) and events[i][0] <= s["unix_time"]:
            open_now += events[i][1]
            i += 1
        rows.append({"t": s["unix_time"], "up": 1, "gpu_util": s["util_pct"], "gpu_mem_mib": s["mem_used_mib"],
                     "gpu_power_w": s["power_w"], "gpu_temp_c": s["temp_c"], "in_flight": open_now})
    return rows


def judge(stage_dir: Path, gpu_dir: Path, names: tuple[str, ...] = ("GpuIdleWithWork", "ReadyWithEmptyGpu")) -> tuple[list[dict], list[rules.Alert]]:
    """The rebuilt series and the alerts of the rules that can be judged from it."""
    rows = series_from_stage(stage_dir, gpu_samples(gpu_dir))
    chosen = [r for r in rules.load()["rules"] if r["name"] in names]
    return rows, rules.evaluate(rows, chosen)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", type=Path)
    ap.add_argument("--gpu-dir", type=Path, required=True, help="directory with the gpu_samples_*.csv.gz of the card")
    args = ap.parse_args()
    rows, alerts = judge(args.stage, args.gpu_dir)
    print(json.dumps({"ticks": len(rows), "alerts": [asdict(a) for a in alerts]}, indent=2))
    return 1 if alerts else 0


if __name__ == "__main__":
    raise SystemExit(main())
