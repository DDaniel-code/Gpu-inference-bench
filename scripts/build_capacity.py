"""Build the data of docs/capacity.html from the capacity sweeps.

    python scripts/build_capacity.py            # write docs/data/capacity-data.js
    python scripts/build_capacity.py --check    # fail if the file is not what the records give

Everything comes from results/capacity/<card>/ (one directory per rate with every request, and the
server's log) and, for the older peak figure, from results/summary/cells.csv. The judgement and the
number of cards are those of capacity/plan.py; the page does no arithmetic of its own. Numbers that
the page prints are formatted here, once.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from capacity import plan  # noqa: E402
from gpubench.gpus import GPUS  # noqa: E402

RAW = ROOT / "results" / "capacity"
CELLS = ROOT / "results" / "summary" / "cells.csv"
OUT = ROOT / "docs" / "data" / "capacity-data.js"
CARDS = ("a40", "a100")
SPARE = 1
DEMAND_MAX, DEMAND_DEFAULT = 120, 40          # the slider: whole requests a second
LOG_CLOCK = timezone(timedelta(hours=-6))     # the server's log has the cluster's local time (CST) and no time zone
LOG_LINE = re.compile(r"INFO (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) .*Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")


def pct(share: float) -> str:
    return f"{100 * share:.1f}".removesuffix(".0")


def server_log(card: str, year: int) -> list[dict]:
    """What the server wrote about itself every ten seconds: requests in work, requests waiting, memory for them."""
    out = []
    for line in gzip.open(RAW / card / "server.log.gz", "rt"):
        m = LOG_LINE.search(line)
        if m:
            month, day, h, mi, s, running, waiting = map(int, m.groups()[:7])
            out.append({"t": datetime(year, month, day, h, mi, s, tzinfo=LOG_CLOCK).timestamp(), "running": running, "waiting": waiting,
                        "memory": float(m.group(8))})
    return out


def read(card: str, promise: dict) -> dict:
    settings = json.loads((RAW / card / "sweep.json").read_text())
    rep = plan.report([RAW / card / name for name in settings["rates_run"]], promise)
    runs, log = [], None
    for r in rep["runs"]:
        d = RAW / card / r["run"]
        summary = json.loads((d / "summary.json").read_text())
        records = [json.loads(line) for line in (d / "requests.jsonl").read_text().splitlines() if line.strip()]
        start = summary["started_unix"]
        if log is None:
            log = server_log(card, datetime.fromtimestamp(start, LOG_CLOCK).year)
        seen = [x for x in log if start <= x["t"] <= start + summary["wall_s"]]
        end = [x for x in records if x["ok"] and x["t_due"] >= r["seconds"] * 2 / 3]
        # means, because the mean wait and the mean writing time add up to the mean of the whole answer
        wait, whole = mean(x["ttft_from_due_s"] for x in end), mean(x["e2e_from_due_s"] for x in end)
        runs.append({"judged": r, "summary": summary, "records": records, "log": seen, "wait": wait, "write": whole - wait})
    return {"settings": settings, "report": rep, "runs": runs}


def build() -> dict:
    promise = plan.load_promise()
    sweeps = {c: read(c, promise) for c in CARDS}
    cells = pd.read_csv(CELLS)
    first = sweeps[CARDS[0]]["settings"]
    cards = []
    for c in CARDS:
        s, rep = sweeps[c], sweeps[c]["report"]
        peak = plan.peak_rate(cells, c, first["model"], first["prompt"])
        runs = []
        for x in s["runs"]:
            j = x["judged"]
            runs.append({
                "rate": j["rate"], "rate_text": f"{j['rate']:.2f}", "kept": j["kept"], "requests_text": f"{j['whole']['requests']:,}",
                "first_share": j["whole"]["first_token"], "first_text": pct(j["whole"]["first_token"]),
                "answer_share": j["whole"]["answer"], "answer_text": pct(j["whole"]["answer"]),
                "end_first_text": pct(j["last_third"]["first_token"]), "end_answer_text": pct(j["last_third"]["answer"]),
                "answer_p95_text": f"{j['answer_p95_s']:.1f}",
                "wait_s": round(x["wait"], 2), "wait_text": f"{x['wait']:.1f}", "write_s": round(x["write"], 2), "write_text": f"{x['write']:.1f}",
                "whole_text": f"{x['wait'] + x['write']:.1f}",
                "open_peak": j["peak_in_flight"], "log_running": max(p["running"] for p in x["log"]),
                "log_waiting": max(p["waiting"] for p in x["log"]), "log_memory": max(p["memory"] for p in x["log"]),
                "held_back": x["summary"]["backlog_peak"],
            })
        cards.append({
            "id": c, "short": GPUS[c]["short"], "vram_gb": GPUS[c]["vram_gb"],
            "day": datetime.fromtimestamp(s["runs"][0]["summary"]["started_unix"], timezone.utc).strftime("%Y-%m-%d"),
            "kept": rep["kept_rate"], "kept_text": f"{rep['kept_rate']:.2f}", "broke": rep["broke_rate"], "broke_text": f"{rep['broke_rate']:.2f}",
            "runs": runs, "peak": peak["rate"], "peak_text": f"{peak['rate']:.2f}", "peak_open": peak["concurrency"],
            "open_at_kept": next(r["open_peak"] for r in runs if r["rate"] == rep["kept_rate"]),
            "plan": [plan_row(d, rep["kept_rate"]) for d in range(1, DEMAND_MAX + 1)],
        })

    by_id = {c["id"]: c for c in cards}
    a40, a100 = by_id["a40"], by_id["a100"]
    at = lambda card, rate: next(r for r in card["runs"] if r["rate"] == rate)  # noqa: E731
    top = max(r["wait_s"] + r["write_s"] for c in cards for r in (at(c, c["kept"]), at(c, c["broke"])))
    time_max = 5 * math.ceil(max(top, promise["answer_s"]) / 5)
    rate_max = 10 * math.ceil(max(max(c["kept"], c["peak"]) for c in cards) / 10)
    everyone = [x for c in CARDS for r in sweeps[c]["runs"] for x in r["records"]]
    late = max(CARDS, key=lambda c: at(by_id[c], by_id[c]["broke"])["log_waiting"])
    compared = 100                              # the demand at which the old figure and the promise are compared
    return {
        "promise": {"first_text": f"{promise['first_token_s']:g}", "answer_s": promise["answer_s"], "answer_text": f"{promise['answer_s']:g}",
                    "share": promise["share"], "share_text": pct(promise["share"]), "unanswered_text": pct(promise["unanswered"])},
        "request": {"tokens": first["output_tokens"], "prompt_tokens_text": f"{round(median(x['prompt_tokens'] for x in everyone), -1):.0f}",
                    "chars_text": f"{round(median(x['completion_chars'] for x in everyone), -1):.0f}", "model": first["model"],
                    "seconds_text": f"{first['seconds']:g}"},
        "cards": cards,
        "demand": {"max": DEMAND_MAX, "default": DEMAND_DEFAULT, "spare": SPARE},
        "time_axis": {"max": time_max, "ticks": list(range(0, time_max + 1, 5))},
        "rate_axis": {"max": rate_max, "ticks": list(range(0, rate_max + 1, 10))},
        "share_axis": {"max": 100, "ticks": [0, 25, 50, 75, 100]},
        "say": {
            "ratio_text": f"{a100['kept'] / a40['kept']:.1f}",
            "queue_card": by_id[late]["short"], "places": max(r["log_running"] for r in by_id[late]["runs"]),
            "memory_text": f"{math.ceil(max(r['log_memory'] for r in by_id[late]['runs'])):d}",
            "compared": compared,
            "by_peak": {c["id"]: math.ceil(compared / c["peak"]) for c in cards},
            "by_promise": {c["id"]: plan.cards(compared, c["kept"], SPARE)["to_keep_the_promise"] for c in cards},
        },
        "sources": {"records": "results/capacity/", "promise": "capacity/promise.yaml", "code": "capacity/plan.py", "peak": "results/summary/cells.csv"},
    }


def plan_row(demand: int, kept: float) -> dict:
    p = plan.cards(demand, kept, SPARE)
    return {"need": p["to_keep_the_promise"], "used": round(100 * p["share_of_kept_rate_used"], 1), "used_text": f"{100 * p['share_of_kept_rate_used']:.0f}",
            "room_text": f"{p['to_keep_the_promise'] * kept - demand:.1f}"}


def text(data: dict) -> str:
    return ("/* Generated by scripts/build_capacity.py from results/capacity/. Do not edit. */\n"
            "window.CAPACITY_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = text(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print("docs/data/capacity-data.js is out of date: run scripts/build_capacity.py")
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted) / 1000:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
