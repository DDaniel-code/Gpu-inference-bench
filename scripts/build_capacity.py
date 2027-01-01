"""Build docs/capacity.html from the capacity sweeps.

    python scripts/build_capacity.py            # write docs/capacity.html
    python scripts/build_capacity.py --check    # fail if the page is not what the records give

Everything comes from results/capacity/<card>/ (one directory per rate with every request, and the
server's log) and, for the older peak figure, from results/summary/cells.csv. The judgement and the
number of cards are those of capacity/plan.py; the page does no arithmetic of its own. Numbers that
the page prints are formatted here, once. The page's words are in scripts/capacity_page.html. Its
one script, docs/assets/capacity.js, moves the slider: it shows another line of the plan that is
written into the page here, and the page reads the same without it.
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
from plain_page import bar_rows, esc, fill, legend, listed, stack_row, table, title, write_or_check  # noqa: E402

RAW = ROOT / "results" / "capacity"
CELLS = ROOT / "results" / "summary" / "cells.csv"
OUT = ROOT / "docs" / "capacity.html"
TEMPLATE = ROOT / "scripts" / "capacity_page.html"
TABLE_STEP = 20                               # the table of counts has a line for every so many requests a second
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


def picked(d: dict) -> dict:
    """For the page: the numbers of its sentences, picked out of the data."""
    s, pr, rq = d["say"], d["promise"], d["request"]
    a, b = d["cards"]                                             # the smaller card and the larger
    at = lambda card, rate: next(r for r in card["runs"] if r["rate"] == rate)       # noqa: E731
    kept = {c["id"]: at(c, c["kept"]) for c in d["cards"]}
    broke = {c["id"]: at(c, c["broke"]) for c in d["cards"]}
    after = a["runs"][a["runs"].index(broke[a["id"]]) + 1]         # one step further on the smaller card
    n = d["demand"]["default"]
    line = {c["id"]: c["plan"][n - 1] for c in d["cards"]}
    assert s["queue_card"] == b["short"] and broke[a["id"]]["log_waiting"] == 0 and after["log_running"] == s["places"] == max(r["log_running"] for r in b["runs"])
    assert len({c["peak_open"] for c in d["cards"]}) == 1 and a["kept"] < b["kept"]
    say = {
        "share": pr["share_text"], "first": pr["first_text"], "answer": pr["answer_text"],
        "prompt_tokens": rq["prompt_tokens_text"], "tokens": str(rq["tokens"]), "chars": rq["chars_text"], "seconds": rq["seconds_text"], "model": rq["model"],
        "days": listed([f"{c['day']} ({c['short']})" for c in d["cards"]]), "promise_file": d["sources"]["promise"], "code": d["sources"]["code"],
        "card_a": a["short"], "card_b": b["short"], "kept_a": a["kept_text"], "broke_a": a["broke_text"], "kept_b": b["kept_text"], "broke_b": b["broke_text"],
        "ratio": s["ratio_text"], "late_a": broke[a["id"]]["answer_text"], "late_b": broke[b["id"]]["answer_text"],
        "demand": str(n), "spare": str(d["demand"]["spare"]), "need_a": str(line[a["id"]]["need"]), "need_b": str(line[b["id"]]["need"]),
        "used_a": line[a["id"]]["used_text"], "used_b": line[b["id"]]["used_text"],
        "first_a": broke[a["id"]]["first_text"], "running_a": str(broke[a["id"]]["log_running"]),
        "write_a": broke[a["id"]]["write_text"], "write_a_kept": kept[a["id"]]["write_text"],
        "wait_b": broke[b["id"]]["wait_text"], "places": str(s["places"]), "waiting_b": str(broke[b["id"]]["log_waiting"]), "memory": s["memory_text"],
        "next_a": after["rate_text"],
        "peak_a": a["peak_text"], "peak_b": b["peak_text"], "peak_open": str(a["peak_open"]), "compared": str(s["compared"]),
        "by_peak_a": str(s["by_peak"][a["id"]]), "by_peak_b": str(s["by_peak"][b["id"]]),
        "by_promise_a": str(s["by_promise"][a["id"]]), "by_promise_b": str(s["by_promise"][b["id"]]),
    }
    return {"d": d, "say": say, "kept": kept, "broke": broke, "line": line}


# ---------------------------------------------------------------------------------------------
# figures and tables


def limit_figure(b: dict) -> str:
    """Per card: the share of whole answers in time at every load tried, against the share that was promised."""
    d = b["d"]
    keys = legend(("dash", "the share that was promised"), ("look", "promise broken"))
    rows = ""
    for c in d["cards"]:
        rows += title(c["short"]) + bar_rows([(f"{r['rate_text']} requests a second: {'kept' if r['kept'] else 'broken'}", 100 * r["answer_share"], f"{r['answer_text']} % in time", not r["kept"])
                                              for r in c["runs"]], top=d["share_axis"]["max"], ref=100 * d["promise"]["share"])
    return f'{keys}<div class="bars stacked">{rows}</div>'


def count_line(c: dict, p: dict, spare: int) -> str:
    """One card's line of the plan, as the page shows it. docs/assets/capacity.js writes the same line for another number."""
    boxes = '<i class="box"></i>' * p["need"] + '<i class="box light"></i>' * spare
    return (f'<p class="count-name"><b>{esc(c["short"])}</b> up to {c["kept_text"]} requests a second each</p><p class="units">{boxes}</p>'
            f'<p class="count-say"><b class="count-n">{p["need"]} + {spare} spare = {p["need"] + spare} cards</b> · '
            f'<span class="count-used">{p["used_text"]}</span> % of the load that kept the promise, room for <span class="count-room">{p["room_text"]}</span> more requests a second</p>')


def cards_figure(b: dict) -> str:
    """The plan for the number the page opens with, and in each card's block every other line of it for the slider."""
    d = b["d"]
    dm, spare = d["demand"], d["demand"]["spare"]
    keys = legend(("main", "a card that answers requests"), ("light", "a spare"))
    blocks = ""
    for c in d["cards"]:
        plan_lines = json.dumps([[p["need"], p["need"] + spare, p["used_text"], p["room_text"]] for p in c["plan"]], separators=(",", ":"))
        blocks += f'<div class="count" data-plan="{esc(plan_lines)}">{count_line(c, b["line"][c["id"]], spare)}</div>'
    ask = (f'<p class="ask"><label for="demand">Requests arriving each second</label> <output id="demand-out" for="demand">{dm["default"]}</output>'
           f'<input type="range" id="demand" min="1" max="{dm["max"]}" step="1" value="{dm["default"]}" hidden></p>')
    return f'<div class="counts">{ask}{keys}{blocks}</div>'


def breaking_figure(b: dict) -> str:
    """Per card, the last step that kept the promise and the first that broke it: the wait for the first word, then the writing."""
    d = b["d"]
    keys = legend(("look", "waiting for the first word"), ("main", "the answer is being written"), ("dash", "the time promised for the whole answer"))
    rows = ""
    for c in d["cards"]:
        for r, word in ((b["kept"][c["id"]], "kept"), (b["broke"][c["id"]], "broken")):
            rows += stack_row(f"{c['short']}, {r['rate_text']} requests a second: {word}", [(r["wait_s"], "look"), (r["write_s"], "main")], d["time_axis"]["max"],
                              f"{r['whole_text']} s in all", ref=d["promise"]["answer_s"])
    return f'{keys}<div class="bars stacked">{rows}</div>'


def peak_figure(b: dict) -> str:
    d = b["d"]
    keys = legend(("look", "the load at which the promise was kept"))
    rows = ""
    for c in d["cards"]:
        rows += title(c["short"]) + bar_rows([(f"earlier peak figure, with {c['peak_open']} requests kept open", c["peak"], c["peak_text"], False),
                                              (f"promise kept at, with up to {c['open_at_kept']} open", c["kept"], c["kept_text"], True)], top=d["rate_axis"]["max"])
    return f'{keys}<div class="bars stacked">{rows}</div>'


def tables(b: dict) -> dict[str, str]:
    d, pr = b["d"], b["d"]["promise"]
    most = f"for at least {pr['share_text']} % of requests"
    out = {"table_promise": table(["What", "Promised", "Why it is counted this way"], [
        ["The first word", f"within {pr['first_text']} seconds, {most}", "Until then the screen is empty and nobody knows whether anything is happening."],
        ["The whole answer", f"within {pr['answer_text']} seconds, {most}", "Counted from the moment the request was made, so time spent in a queue counts too."],
        ["No answer at all", f"for at most {pr['unanswered_text']} % of requests", "A request that fails or is turned away also counts as late."]], text=3)}
    out["table_steps"] = table(["Card", "Requests a second", "Requests sent", "First word in time, %", "Whole answer in time, %", "Whole answer in time in the last third, %",
                                f"{pr['share_text']} % of answers were done within, s", "Promise"],
                               [[c["short"], r["rate_text"], r["requests_text"], r["first_text"], r["answer_text"], r["end_answer_text"], r["answer_p95_text"], "kept" if r["kept"] else "broken"]
                                for c in d["cards"] for r in c["runs"]])
    dm = d["demand"]
    out["table_counts"] = table(["Requests a second", *[c["short"] for c in d["cards"]]],
                                [[str(n), *[f"{c['plan'][n - 1]['need']} + {dm['spare']} spare" for c in d["cards"]]] for n in range(TABLE_STEP, dm["max"] + 1, TABLE_STEP)], text=0)
    out["table_log"] = table(["Card", "Requests a second", "Open at once, at most", "In progress in the server, at most", "Waiting in the server, at most", "Held back by the sender, at most",
                              "Room for running answers in use, at most %"],
                             [[c["short"], r["rate_text"], str(r["open_peak"]), str(r["log_running"]), str(r["log_waiting"]), str(r["held_back"]), str(r["log_memory"])] for c in d["cards"] for r in c["runs"]])
    return out


def page(d: dict) -> str:
    b = picked(d)
    values = {**b["say"], **tables(b), "fig_limit": limit_figure(b), "fig_cards": cards_figure(b), "fig_breaking": breaking_figure(b), "fig_peak": peak_figure(b)}
    return fill(TEMPLATE, values, "Made by scripts/build_capacity.py from scripts/capacity_page.html and results/capacity/.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_capacity.py")


if __name__ == "__main__":
    raise SystemExit(main())
