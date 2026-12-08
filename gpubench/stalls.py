"""Find stalls in recorded runs: spans inside a timed repeat during which the GPU sat idle.

    python -m gpubench.stalls [results/raw]      # one line per stage; exit 1 if a measured stage stalled

During a timed repeat the load generator keeps a fixed number of requests in flight, so the GPU
should be busy the whole time. A run of idle samples means the server stopped serving although
work was waiting: the time is lost to something other than the card, and the repeat no longer
measures the card. The rule needs nothing but the records every run already writes (the GPU
samples of gpubench/gpumon.py and repeats.jsonl), so it can be applied to old runs too.

The rule and its limits come from incidents/2026-12-04-server-stalls.md.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

IDLE_UTIL = 5.0        # a GPU sample at or below this utilisation (%) counts as idle
MIN_SPAN_S = 2.0       # shorter idle runs happen between batches of requests and are not counted
SAMPLE_S = 0.5         # the sampler's interval (gpubench/gpumon.py)
LONG_SPAN_S = 5.0      # one idle span this long marks the stage as stalled
MAX_IDLE_SHARE = 0.02  # so does this share of the timed seconds spent idle


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_samples(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(f)]


def gpu_samples(gpu_dir: Path) -> list[dict]:
    """All GPU samples recorded for one card (one file per job), in time order."""
    rows = [s for f in sorted(gpu_dir.glob("gpu_samples_*.csv.gz")) for s in read_samples(f)]
    return sorted(rows, key=lambda s: s["unix_time"])


def idle_spans(samples: list[dict], t0: float, t1: float) -> list[dict]:
    """Runs of consecutive idle samples inside [t0, t1] that last at least MIN_SPAN_S."""
    spans, run = [], []
    for s in [x for x in samples if t0 <= x["unix_time"] <= t1] + [None]:
        if s is not None and s["util_pct"] is not None and s["util_pct"] <= IDLE_UTIL:
            run.append(s)
            continue
        seconds = run[-1]["unix_time"] - run[0]["unix_time"] + SAMPLE_S if run else 0.0
        if seconds >= MIN_SPAN_S:
            spans.append({"start": run[0]["unix_time"], "seconds": seconds,
                          "power_min_w": min(x["power_w"] for x in run), "temp_min_c": min(x["temp_c"] for x in run)})
        run = []
    return spans


def stage_stalls(stage_dir: Path, samples: list[dict]) -> dict:
    """Idle spans of every timed repeat of one stage, and what they add up to."""
    repeats = read_jsonl(stage_dir / "repeats.jsonl")
    fastest: dict = defaultdict(lambda: float("inf"))
    speeds = defaultdict(list)
    for r in repeats:
        key = (r["prompt"], r["concurrency"])
        fastest[key] = min(fastest[key], r["wall_s"])
        speeds[key].append(r["agg_output_tok_s"])
    rows = []
    for r in repeats:
        spans = idle_spans(samples, r["t_start_unix"], r["t_end_unix"])
        rows.append({**r, "fastest_s": fastest[(r["prompt"], r["concurrency"])], "spans": spans,
                     "idle_s": sum(s["seconds"] for s in spans)})
    t0, t1 = min(r["t_start_unix"] for r in repeats), max(r["t_end_unix"] for r in repeats)
    inside = [s["unix_time"] for s in samples if t0 <= s["unix_time"] <= t1]
    timed = sum(r["wall_s"] for r in repeats)
    idle = sum(r["idle_s"] for r in rows)
    view = {
        "rows": rows, "repeats": len(repeats), "t0": t0, "t1": t1, "timed_s": timed,
        "spans": sum(len(r["spans"]) for r in rows), "with_span": sum(1 for r in rows if r["spans"]),
        "longest": max((s["seconds"] for r in rows for s in r["spans"]), default=0.0),
        "idle_total": idle, "idle_share": idle / timed if timed else 0.0,
        "worst_spread": max((max(v) - min(v)) / (sum(v) / len(v)) for v in speeds.values()),
        "samples": len(inside),
        "sampler_gap_max": max((b - a for a, b in zip(inside, inside[1:])), default=0.0),
    }
    view["verdict"] = verdict(view)
    return view


def verdict(view: dict) -> str:
    """'stalled': do not use the stage as a measurement of the card. 'short stalls': usable, and the
    affected repeats are slower than their neighbours. 'no samples': the rule cannot say."""
    if view["samples"] < view["timed_s"] / SAMPLE_S / 2:
        return "no samples"
    if view["longest"] >= LONG_SPAN_S or view["idle_share"] >= MAX_IDLE_SHARE:
        return "stalled"
    return "short stalls" if view["spans"] else "clean"


def scan(raw: Path) -> list[dict]:
    """Every stage under raw/<gpu>/ and raw/_disturbed/<gpu>/ (the stages that were set aside)."""
    out = []
    for gpu_dir in sorted(p for p in raw.iterdir() if p.is_dir() and not p.name.startswith("_")):
        samples = gpu_samples(gpu_dir)
        places = [(gpu_dir, False), (raw / "_disturbed" / gpu_dir.name, True)]
        for parent, set_aside in places:
            for stage_dir in sorted(p for p in parent.glob("*") if (p / "repeats.jsonl").exists()):
                out.append({"gpu": gpu_dir.name, "stage": stage_dir.name, "set_aside": set_aside,
                            "dir": stage_dir, **stage_stalls(stage_dir, samples)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", nargs="?", default=str(Path(__file__).resolve().parent.parent / "results" / "raw"))
    args = ap.parse_args()
    stalled = 0
    for s in scan(Path(args.raw)):
        where = "set aside" if s["set_aside"] else "measured"
        print(f"{s['gpu']:6} {s['stage']:28} {where:9} {s['verdict']:12} spans {s['spans']:2}  longest {s['longest']:4.1f} s  "
              f"idle {100 * s['idle_share']:5.2f} % of {s['timed_s']:6.0f} timed s")
        stalled += s["verdict"] == "stalled" and not s["set_aside"]
    if stalled:
        print(f"{stalled} measured stage(s) stalled: set them aside and measure again")
    return 1 if stalled else 0


if __name__ == "__main__":
    raise SystemExit(main())
