"""Build docs/watch.html: a recorded stall, the same test without one, and the alert rules.

    python scripts/build_watch.py            # write docs/watch.html
    python scripts/build_watch.py --check    # fail if the page is not what the records give

Everything comes from results/raw/ (through observability/replay.py and gpubench/stalls.py) and from
observability/rules.yaml. The words of the page are in scripts/watch_page.html; its numbers and
figures are put in here. The recordings are drawn here, so the page needs no script in the browser.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gpubench import stalls  # noqa: E402
from observability import replay, rules  # noqa: E402

from plain_page import bar_rows, esc, fill, switch, table, write_or_check  # noqa: E402

RAW = ROOT / "results" / "raw"
OUT = ROOT / "docs" / "watch.html"
TEMPLATE = ROOT / "scripts" / "watch_page.html"
MARGIN = 8                           # seconds shown before and after the longest stall in the close view
AWS = ("l4", "a10g", "l40s")


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(t))


def run(stage_dir: Path, gpu_dir: Path, label: str) -> dict:
    rows, alerts = replay.judge(stage_dir, gpu_dir)
    view = stalls.stage_stalls(stage_dir, stalls.gpu_samples(gpu_dir))
    t0 = rows[0]["t"]
    at = lambda t: round(t - t0, 1)  # noqa: E731
    open_at = lambda t: next(r["in_flight"] for r in rows if r["t"] >= t)  # noqa: E731
    return {
        "label": label, "day": time.strftime("%Y-%m-%d", time.gmtime(t0)), "start_utc": clock(t0),
        "seconds": at(rows[-1]["t"]),
        "t": [at(r["t"]) for r in rows], "util": [round(r["gpu_util"]) for r in rows], "open": [r["in_flight"] for r in rows],
        "alerts": [{"from": at(a.pending_at), "fired": at(a.fired_at), "to": at(a.resolved_at), "clock": clock(a.pending_at),
                    "idle_text": f"{a.resolved_at - a.pending_at:.1f}", "wait_text": f"{a.fired_at - a.pending_at:.1f}",
                    "open": open_at(a.fired_at)} for a in alerts],
        "timed_text": f"{view['timed_s']:.0f}", "idle_text": f"{view['idle_total']:.0f}",
        "idle_share_text": f"{100 * view['idle_share']:.1f}", "longest_text": f"{view['longest']:.1f}",
        "spread_text": f"{100 * view['worst_spread']:.1f}",
    }


def build() -> dict:
    config = rules.load()
    scanned = stalls.scan(RAW)
    aws = [s for s in scanned if s["gpu"] in AWS]
    cluster = [s for s in scanned if s["gpu"] not in AWS and not s["set_aside"]]
    idle_rule = next(r for r in config["rules"] if r["name"] == "GpuIdleWithWork")
    return {
        "card": "H200", "model": "Hermes 3 (8B)",
        "runs": {
            "stalled": run(RAW / "_disturbed" / "h200" / "hermes3-llama3.1-8b__vllm", RAW / "h200", "The run that stalled"),
            "again": run(RAW / "h200" / "hermes3-llama3.1-8b__vllm", RAW / "h200", "The same test, a day later"),
        },
        "rule": {"name": idle_rule["name"], "for_text": f"{idle_rule['for_s']:.0f}", "summary": idle_rule["summary"]},
        "rules": [{"name": r["name"], "severity": r["severity"], "summary": r["summary"], "first_look": r["first_look"]}
                  for r in config["rules"]],
        "objectives": [{"name": s["name"], "description": s["description"], "objective_text": f"{100 * s['objective']:.0f}"}
                       for s in config["slos"]],
        "elsewhere": {
            "aws": {"stages": len(aws), "timed_text": f"{sum(s['timed_s'] for s in aws):,.0f}", "alerts": sum(s["spans"] for s in aws)},
            "cluster": {"stages": len(cluster), "timed_text": f"{sum(s['timed_s'] for s in cluster):,.0f}",
                        "alerts": sum(s["spans"] for s in cluster), "longest_text": f"{max(s['longest'] for s in cluster):.1f}"},
        },
        "sources": {"review": "incidents/2026-12-04-server-stalls.md", "rules": "observability/rules.yaml",
                    "records": "results/raw/_disturbed/h200/hermes3-llama3.1-8b__vllm"},
    }


# ---------------------------------------------------------------------------------------------
# the page


def mmss(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def longest(run: dict) -> dict:
    return max(run["alerts"], key=lambda a: a["to"] - a["from"])


def views(d: dict) -> list[dict]:
    """The three drawings of the first figure: which recording, and from when to when."""
    stalled, again = d["runs"]["stalled"], d["runs"]["again"]
    a = longest(stalled)
    return [{"name": "the run that stalled", "run": "stalled", "from": 0.0, "to": stalled["seconds"]},
            {"name": "its longest stall", "run": "stalled", "from": max(0.0, a["from"] - MARGIN), "to": min(stalled["seconds"], a["to"] + MARGIN)},
            {"name": "the same test a day later", "run": "again", "from": 0.0, "to": again["seconds"]}]


def ticks(view: dict) -> list[float]:
    span = view["to"] - view["from"]
    step = 60 if span > 120 else 10 if span > 40 else 5
    first = -(-view["from"] // step) * step
    return [first + k * step for k in range(int((view["to"] - first) // step) + 1)]


def stepped(t: list[float], values: list[float], x0: float, x1: float, top: float) -> str:
    """A line that holds each reading until the next one, in a drawing 1000 wide and 100 high."""
    X = lambda v: 1000 * (min(max(v, x0), x1) - x0) / (x1 - x0)     # noqa: E731
    Y = lambda v: 100 - 100 * v / top                                # noqa: E731
    out, last = [], None
    for at, v in zip(t, values):
        if at < x0 - 1 or at > x1 + 1:
            continue
        if last is None:
            out.append(f"M{X(at):.1f} {Y(v):.1f}")
        elif v != last:
            out.append(f"H{X(at):.1f}V{Y(v):.1f}")
        last = v
    return "".join(out) + f"H{X(min(t[-1], x1)):.1f}"


def recording(d: dict, view: dict) -> str:
    """One recording between two moments: the card's utilisation above, the open requests below, on one time axis."""
    run = d["runs"][view["run"]]
    x0, x1 = view["from"], view["to"]
    pct = lambda at: 100 * (at - x0) / (x1 - x0)                     # noqa: E731
    inside = [(i, a) for i, a in enumerate(run["alerts"]) if a["to"] > x0 and a["from"] < x1]
    bands = "".join(f'<rect class="band" x="{10 * pct(max(a["from"], x0)):.1f}" y="0" width="{max(2.0, 10 * (pct(min(a["to"], x1)) - pct(max(a["from"], x0)))):.1f}" height="100">'
                    f'<title>Stall {i + 1}, {mmss(a["from"])} into the run: the GPU idle for {a["idle_text"]} s with {a["open"]} {"request" if a["open"] == 1 else "requests"} open; the rule would have fired after {a["wait_text"]} s</title></rect>'
                    for i, a in inside)
    flags = "".join(f'<i class="flag" style="left:{pct(a["fired"]):.2f}%"></i>' for _, a in inside if x0 <= a["fired"] <= x1)
    most = max(run["open"])

    def panel(title: str, values: list, top: float, marks: list[tuple[float, str]], above: str = "") -> str:
        grid = "".join(f'<line class="{"axis" if v == 0 else "grid"}" x1="0" x2="1000" y1="{100 - 100 * v / top:.1f}" y2="{100 - 100 * v / top:.1f}"/>' for v, _ in marks)
        labels = "".join(f'<span class="rec-y" style="top:{100 - 100 * v / top:.1f}%">{text}</span>' for v, text in marks)
        return (f'<p class="bars-title">{title}</p><div class="rec-plot">{above}<svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">'
                f'{bands}{grid}<path class="ln" d="{stepped(run["t"], values, x0, x1, top)}"/></svg>{labels}</div>')

    n = len(inside)
    label = (f'GPU utilisation and open requests from {mmss(x0)} to {mmss(x1)} of {view["name"]}. '
             + (f'{n} spans in which the GPU was idle while requests were open; they are in the table below.' if n else 'No span in which the GPU was idle while requests were open.'))
    axis = "".join(f'<span style="left:{pct(at):.2f}%">{mmss(at)}</span>' for at in ticks(view))
    return (f'<div class="rec" role="img" aria-label="{esc(label)}">'
            + panel("GPU at work", run["util"], 100, [(0, "0"), (50, "50 %"), (100, "100 %")], flags)
            + panel("Requests open", run["open"], most, [(0, "0"), (most / 2, f"{most / 2:g}"), (most, str(most))])
            + f'<div class="rec-x">{axis}</div><p class="rec-unit">minutes and seconds into the run</p>'
              f'<p class="rec-unit">Recorded on {run["day"]} from {run["start_utc"]} UTC: {run["timed_text"]} measured seconds.</p></div>')


def recording_figure(d: dict) -> str:
    keys = ('<div class="legend"><span class="key"><i class="swatch"></i>what was recorded, twice a second</span>'
            '<span class="key"><i class="box wash"></i>GPU idle while requests were open</span>'
            '<span class="key"><i class="flag"></i>moment the rule would have fired</span></div>')
    return switch("recording", "Which recording, and how much of it", [(v["name"], recording(d, v)) for v in views(d)], keys)


def alerts_figure(d: dict) -> str:
    e, runs = d["elsewhere"], d["runs"]
    said = lambda n: "no alert" if n == 0 else f"{n} alerts"        # noqa: E731
    rows = [(runs["stalled"]["label"], len(runs["stalled"]["alerts"]), said(len(runs["stalled"]["alerts"])), True),
            (runs["again"]["label"], len(runs["again"]["alerts"]), said(len(runs["again"]["alerts"])), False),
            (f"{e['aws']['stages']} runs on rented cloud cards, {e['aws']['timed_text']} measured seconds", e["aws"]["alerts"], said(e["aws"]["alerts"]), False),
            (f"The other {e['cluster']['stages']} runs on the shared research cluster, {e['cluster']['timed_text']} measured seconds", e["cluster"]["alerts"], said(e["cluster"]["alerts"]), False)]
    return f'<div class="bars stacked">{bar_rows(rows)}</div>'


def kinds(d: dict) -> dict:
    return {"page": sum(r["severity"] == "page" for r in d["rules"]), "warn": sum(r["severity"] == "warn" for r in d["rules"])}


def rules_figure(d: dict) -> str:
    k = kinds(d)
    rows = [("Rules that call a person at once", k["page"], str(k["page"]), True), ("Rules that only leave a note", k["warn"], str(k["warn"]), False)]
    return f'<div class="bars stacked">{bar_rows(rows)}</div>'


def tables(d: dict) -> dict:
    stalls = [[str(i + 1), a["clock"], mmss(a["from"]), f"{a['idle_text']} s", f"{a['wait_text']} s", str(a["open"])] for i, a in enumerate(d["runs"]["stalled"]["alerts"])]
    rules_ = [[esc(r["summary"]), "calls a person" if r["severity"] == "page" else "leaves a note", esc(r["first_look"])] for r in d["rules"]]
    return {"table_stalls": table(["Stall", "Began (UTC)", "Into the run", "GPU idle for", "Alert after", "Requests open"], stalls),
            "table_rules": table(["What the rule says", "What it does", "Where to look first"], rules_, text=3),
            "page_rules": "".join(f"<li>{esc(r['summary'])}</li>" for r in d["rules"] if r["severity"] == "page"),
            "objectives": "".join(f"<li>{esc(o['description'])} Target: {o['objective_text']} % of the time.</li>" for o in d["objectives"])}


def picked(d: dict) -> dict:
    """The numbers of the page's sentences, picked out of the data."""
    stalled, again, e, k = d["runs"]["stalled"], d["runs"]["again"], d["elsewhere"], kinds(d)
    waits = {a["wait_text"] for a in stalled["alerts"]}
    # the page says in plain words what these recordings showed; other records need other words
    assert len(waits) == 1 and not again["alerts"] and e["aws"]["alerts"] == 0 and e["cluster"]["alerts"] > 0
    assert d["rule"]["summary"].endswith(".") and k["page"] + k["warn"] == len(d["rules"])
    assert float(next(iter(waits))) == float(d["rule"]["for_text"])                # the rule waits as long as it says
    return {
        "card": d["card"], "model": d["model"], "n": str(len(stalled["alerts"])), "minutes": str(round(stalled["seconds"] / 60)),
        "longest": stalled["longest_text"], "idle": stalled["idle_text"], "timed": stalled["timed_text"], "share": stalled["idle_share_text"],
        "spread": again["spread_text"],
        "wait": waits.pop(), "rule": esc(d["rule"]["summary"]), "long_open": str(longest(stalled)["open"]),
        "aws_timed": e["aws"]["timed_text"], "cluster_alerts": str(e["cluster"]["alerts"]), "cluster_longest": e["cluster"]["longest_text"],
        "cluster_timed": e["cluster"]["timed_text"], "cluster_stages": str(e["cluster"]["stages"]),
        "n_rules": str(len(d["rules"])), "n_page": str(k["page"]), "n_warn": str(k["warn"]),
        "records": d["sources"]["records"], "rules_file": d["sources"]["rules"],
    }


def drawn(d: dict) -> dict:
    """What the figures and tables print that is worked out here and not a number of the data: moments as minutes and seconds, and counts."""
    moments = [mmss(at) for v in views(d) for at in ticks(v)] + [mmss(a["from"]) for a in d["runs"]["stalled"]["alerts"]]
    most = {name: max(run["open"]) for name, run in d["runs"].items()}
    return {"moments": moments, "most_open": most, "half_open": {n: f"{m / 2:g}" for n, m in most.items()}, "scale": ["0", "50", "100"],
            "stalls": list(range(1, len(d["runs"]["stalled"]["alerts"]) + 1)), "kinds": kinds(d), "rules": len(d["rules"]),
            "minutes": round(d["runs"]["stalled"]["seconds"] / 60)}


def page(d: dict) -> str:
    values = {**picked(d), **tables(d), "fig_recording": recording_figure(d), "fig_alerts": alerts_figure(d), "fig_rules": rules_figure(d)}
    return fill(TEMPLATE, values, "Made by scripts/build_watch.py from scripts/watch_page.html, results/raw/ and observability/rules.yaml.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_watch.py")


if __name__ == "__main__":
    raise SystemExit(main())
