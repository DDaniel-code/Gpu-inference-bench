"""Recompute the headline numbers of results/summary/cells.csv straight from the raw records.

    python scripts/verify_summary.py [--raw results/raw] [--summary results/summary]

This deliberately shares no code with gpubench/summarize.py (plain Python, no pandas): throughput is
recomputed from the per-request token counts and the repeat wall times, percentiles from the
per-request latencies, cost from configs/pricing.yaml. Exits non-zero when a value differs by more
than 0.1 %.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (the definition numpy and pandas use by default)."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary"))
    args = ap.parse_args()

    prices = {v["gpu_label"]: v.get("usd_per_hour")
              for v in yaml.safe_load((ROOT / "configs" / "pricing.yaml").read_text())["instances"].values()}
    requests: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    walls: dict[tuple, dict[int, float]] = defaultdict(dict)
    for path in sorted(Path(args.raw).glob("[!_]*/*/requests.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            requests[(r["gpu"], r["model"], r["engine"], r["prompt"], r["concurrency"])][r["repeat"]].append(r)
    for path in sorted(Path(args.raw).glob("[!_]*/*/repeats.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            walls[(r["gpu"], r["model"], r["engine"], r["prompt"], r["concurrency"])][r["repeat"]] = r["wall_s"]

    checked = bad = 0
    with open(Path(args.summary) / "cells.csv") as f:
        for row in csv.DictReader(f):
            key = (row["gpu"], row["model"], row["engine"], row["prompt"], int(row["concurrency"]))
            reps = requests.get(key, {})
            ok = [r for rs in reps.values() for r in rs if r["ok"]]
            full = [rep for rep, rs in reps.items() if rs and all(r["ok"] for r in rs)]
            expect: dict[str, float] = {}
            if ok:
                expect["ttft_p50_s"] = percentile([r["ttft_s"] for r in ok], 0.5)
                expect["ttft_p95_s"] = percentile([r["ttft_s"] for r in ok], 0.95)
                expect["e2e_p50_s"] = percentile([r["e2e_s"] for r in ok], 0.5)
                expect["e2e_p95_s"] = percentile([r["e2e_s"] for r in ok], 0.95)
            if full:
                rates = [sum(r["completion_tokens"] for r in reps[rep]) / walls[key][rep] for rep in full]
                expect["agg_tok_s_mean"] = sum(rates) / len(rates)
                if prices.get(key[0]):
                    costs = [prices[key[0]] / (x * 3600) * 1e6 for x in rates]
                    expect["usd_per_m_output_tokens"] = sum(costs) / len(costs)
                elif row.get("usd_per_m_output_tokens"):       # a GPU without an hourly price has no cost
                    bad += 1
                    print(f"UNEXPECTED {key}: summary has a cost, configs/pricing.yaml has no price")
            for name, value in expect.items():
                checked += 1
                got = float(row[name]) if row.get(name) else float("nan")
                if not math.isclose(got, value, rel_tol=1e-3):
                    bad += 1
                    print(f"MISMATCH {key} {name}: summary {got}, recomputed {value:.6g}")
            for name in ("agg_tok_s_mean", "ttft_p50_s"):
                if name not in expect and row.get(name):
                    bad += 1
                    print(f"UNEXPECTED {key} {name}: summary has {row[name]}, raw records give none")
    print(f"{checked} values checked against the raw records, {bad} mismatches")
    return 1 if bad or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
