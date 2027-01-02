"""Build docs/drills.html from the recorded fault drills.

    python scripts/build_drills.py            # write docs/drills.html
    python scripts/build_drills.py --check    # fail if the page is not what the records give

Everything comes from results/reliability/stub/ (incidents.jsonl and report.json, written by
`python -m reliability.drills`). The words of the page are in scripts/drills_page.html; its
numbers and figures are put in here. The page needs no script in the browser.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plain_page import ROOT, WORDS, esc, fill, legend, bar_rows, stack_row, table, write_or_check  # noqa: E402

RUN = ROOT / "results" / "reliability" / "stub"
OUT = ROOT / "docs" / "drills.html"
TEMPLATE = ROOT / "scripts" / "drills_page.html"

# name on the page, what was done (may use the run's options), how it shows itself to the supervisor
FAULTS = {
    "kill": ("The program is ended", "The server's program is ended from outside, as a crash would end it."),
    "hang": ("The program freezes", "The server is frozen in place. It still exists and holds its memory, and answers nothing."),
    "errors": ("Every answer is an error", "The server stays up and replies to every request with an error message."),
    "slow": ("Answers come too late", "Every answer starts {slow_delay_s:g} seconds later than it should. Nothing is refused."),
    "memory-held": ("It ends, and its memory is taken", "The program is ended, and for {hold_s:g} seconds every attempt to start it again "
                                                         "fails, as it would while another program holds the GPU's memory."),
}
NOTICED = {
    "process exited": ("the program was gone", "program gone"),
    "timeout": ("{fail_after} questions in a row got no answer within {probe_timeout_s:g} s", "no answer in time"),
    "HTTP 500": ("{fail_after} questions in a row were answered with an error message", "error message"),
    "slow": ("{fail_after} answers in a row took longer than {slow_s:g} s", "answer too slow"),
}


def sec(x: float | None) -> str | None:
    return None if x is None else f"{x:.1f}"


def parts(phases: dict | None) -> dict:
    """The repair in three pieces a reader can follow: restarts that failed, the restart that worked, checking it."""
    if not phases:
        return {"failed_text": None, "restart_text": None, "check_text": None}
    return {"failed_text": sec(phases["failed_starts_s"]) if phases["failed_starts_s"] >= 0.05 else None,
            "restart_text": sec(phases["stop_s"] + phases["start_s"]), "check_text": sec(phases["first_answer_s"] + phases["verify_s"])}


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def build() -> dict:
    records = [json.loads(line) for line in (RUN / "incidents.jsonl").read_text().splitlines() if line.strip()]
    setup = json.loads((RUN / "report.json").read_text())["setup"]
    policy, options = setup["policy"], setup["options"]
    words = {**policy, **options}
    faults = []
    for key in dict.fromkeys(r["fault"] for r in records):
        mine = [r for r in records if r["fault"] == key]
        reasons = sorted({r["reason"].split(" (")[0] for r in mine if r["reason"]})
        noticed = [NOTICED[x] for x in reasons]
        name, what = FAULTS[key]
        faults.append({
            "key": key, "name": name, "what": what.format(**words),
            "noticed_as": " or ".join(n[0].format(**words) for n in noticed), "noticed_short": " or ".join(n[1] for n in noticed),
            "mttd": median([r["mttd_s"] for r in mine if r["mttd_s"] is not None]),
            "mttr": median([r["mttr_s"] for r in mine if r["mttr_s"] is not None]),
            "runs": [{"mttd": r["mttd_s"], "mttr": r["mttr_s"], "mttd_text": sec(r["mttd_s"]), "mttr_text": sec(r["mttr_s"]),
                      "restarts_failed": r["restarts_failed"], **parts(r.get("phases")),
                      "due": r["load"]["due_during_incident"] if "load" in r else None,
                      "failed": r["load"]["failed_during_incident"] if "load" in r else None} for r in mine],
        })
    for f in faults:
        f["mttd_text"], f["mttr_text"] = sec(f["mttd"]), sec(f["mttr"])
    noticed_faults = [f for f in faults if f["mttd"] is not None]
    longest = max([r["mttr_s"] or r["mttd_s"] or 0.0 for r in records] + [1.0])
    step = 1 if longest <= 5 else 2 if longest <= 12 else 5
    axis_max = step * math.ceil(longest / step + 0.01)
    loads = [r["load"] for r in records if "load" in r]
    failed_restart = [r for r in records if r["restarts_failed"]]
    brief = lambda f: {"name": f["name"], "mttd_text": f["mttd_text"]}  # noqa: E731
    return {
        "day": time.strftime("%Y-%m-%d", time.gmtime(min(r["injected_at"] for r in records))),
        "repeats": setup["repeats"],
        "policy": {"interval_text": f"{policy['interval_s']:g}", "timeout_text": f"{policy['probe_timeout_s']:g}",
                   "slow_text": f"{policy['slow_s']:g}", "fail_after": policy["fail_after"], "verify": policy["verify_requests"],
                   "max_restarts": policy["max_restarts"]},
        "load": {"rate_text": f"{options['load_rate']:g}"},
        "axis_max": axis_max, "ticks": list(range(0, axis_max + 1, step)),
        "faults": faults,
        "quickest": brief(min(noticed_faults, key=lambda f: f["mttd"])), "slowest": brief(max(noticed_faults, key=lambda f: f["mttd"])),
        "totals": {
            "drills": len(records), "detected": sum(r["detected"] for r in records), "recovered": sum(r["recovered"] for r in records),
            "restarts_failed": sum(r["restarts_failed"] for r in records),
            "with_failed_restart": len(failed_restart), "recovered_after_failed_restart": sum(r["recovered"] for r in failed_restart),
            "due_during": sum(x["due_during_incident"] for x in loads), "failed_during": sum(x["failed_during_incident"] for x in loads),
            "failed_after": sum(x["failed_after_recovery"] for x in loads),
            "after_text": f"{sum(x['due_after_recovery'] for x in loads):,}",
            "due_during_text": f"{sum(x['due_during_incident'] for x in loads):,}",
            "failed_during_text": f"{sum(x['failed_during_incident'] for x in loads):,}",
        },
        "sources": {"records": "results/reliability/stub/incidents.jsonl", "code": "reliability/"},
    }


# ---------------------------------------------------------------------------------------------
# the page


def picked(d: dict) -> dict:
    """The numbers of the page's sentences, picked out of the data."""
    t, p = d["totals"], d["policy"]
    # the page says in plain words what these drills showed; other records need other words
    assert t["detected"] == t["recovered"] == t["drills"] and t["failed_after"] == 0
    assert t["recovered_after_failed_restart"] == t["with_failed_restart"] > 0
    held = [f for f in d["faults"] if any(r["restarts_failed"] for r in f["runs"])]
    assert len(held) == 1 and held[0] is d["faults"][-1] and d["slowest"]["name"] != d["quickest"]["name"]
    options = json.loads((RUN / "report.json").read_text())["setup"]["options"]
    return {
        "drills": str(t["drills"]), "n_faults": WORDS[len(d["faults"])], "repeats": WORDS[d["repeats"]], "day": d["day"],
        "rate": d["load"]["rate_text"], "interval": p["interval_text"], "timeout": p["timeout_text"], "slow_s": p["slow_text"],
        "fail_after": WORDS[p["fail_after"]], "fail_after_cap": WORDS[p["fail_after"]].capitalize(), "verify": WORDS[p["verify"]], "max_restarts": WORDS[p["max_restarts"]],
        "quick_s": d["quickest"]["mttd_text"], "late_s": d["slowest"]["mttd_text"], "late_name": d["slowest"]["name"].lower(),
        "hold": f"{options['hold_s']:g}", "restarts_failed": str(t["restarts_failed"]), "with_failed": WORDS[t["with_failed_restart"]],
        "failed_during": t["failed_during_text"], "due_during": t["due_during_text"], "after": t["after_text"], "axis": str(d["axis_max"]),
        "code": d["sources"]["code"],
    }


def said(f: dict, r: dict, i: int) -> str:
    """One drill in a sentence or two, for the bar's own description."""
    out = f"Drill {i + 1} of {len(f['runs'])}: noticed after {r['mttd_text']} s ({f['noticed_as']}); answering again, and checked, after {r['mttr_text']} s."
    if r["failed_text"]:
        out += f" Of the repair, {r['failed_text']} s went on {r['restarts_failed']} restarts that failed."
    return out + f" {r['failed']} of the {r['due']} ordinary requests in that time got no answer."


def drills_figure(d: dict) -> str:
    """Every drill as a thin bar on one scale: not yet noticed, restarts that failed, restarting and checking."""
    top, out = d["axis_max"], []
    for f in d["faults"]:
        runs = []
        for i, r in enumerate(f["runs"]):
            failed = float(r["failed_text"] or 0)
            parts = [(r["mttd"], "look"), (failed, "light"), (r["mttr"] - r["mttd"] - failed, "main")]
            segs = "".join(f'<i class="seg {kind}" style="width:{100 * v / top:.2f}%"></i>' for v, kind in parts if v > 0)
            runs.append(f'<span class="bar-track stack thin" title="{esc(said(f, r, i))}">{segs}</span>')
        out.append(f'<span class="bar-name"><b>{esc(f["name"])}.</b> {esc(f["what"])}</span>'
                   f'<span class="runs" role="img" aria-label="{esc(f["name"])}: {len(f["runs"])} drills, noticed after {f["mttd_text"]} s and answering again after {f["mttr_text"]} s in the middle one">{"".join(runs)}</span>'
                   f'<span class="bar-val">{f["mttd_text"]} s to notice<br>{f["mttr_text"]} s to answer again</span>')
    keys = legend(("look", "broken, not yet noticed"), ("light", "restarts that failed"), ("main", "being restarted and checked"))
    return keys + f'<div class="bars stacked">{"".join(out)}</div>'


def notice_figure(d: dict) -> str:
    rows = [(f["name"], f["mttd"], f"{f['mttd_text']} s", f["name"] == d["slowest"]["name"]) for f in d["faults"]]
    return f'<div class="bars stacked">{bar_rows(rows)}</div>'


def requests_figure(d: dict) -> str:
    t = d["totals"]
    after = int(t["after_text"].replace(",", ""))
    rows = [stack_row("While an incident was open", [(t["failed_during"], "look"), (t["due_during"] - t["failed_during"], "light")], t["due_during"],
                      f"{t['failed_during_text']} of {t['due_during_text']} without an answer"),
            stack_row("After the supervisor had said “recovered”", [(t["failed_after"], "look"), (after - t["failed_after"], "light")], after,
                      f"{t['failed_after']} of {t['after_text']} without an answer")]
    return legend(("look", "got no answer"), ("light", "answered")) + f'<div class="bars stacked">{"".join(rows)}</div>'


def drills_table(d: dict) -> str:
    rows = []
    for f in d["faults"]:
        for i, r in enumerate(f["runs"]):
            rows.append([esc(f["name"]), str(i + 1), f"{r['mttd_text']} s", esc(f["noticed_short"]), f"{r['mttr_text']} s", f"{r['restart_text']} s",
                         f"{r['check_text']} s", str(r["restarts_failed"]), f"{r['failed']} of {r['due']}"])
    return table(["Fault", "Drill", "Noticed after", "Noticed as", "Working again after", "of which restarting", "of which checking",
                  "Restarts that failed", "Requests without an answer"], rows)


def page(d: dict) -> str:
    values = {**picked(d), "fig_drills": drills_figure(d), "fig_notice": notice_figure(d), "fig_requests": requests_figure(d), "table_drills": drills_table(d)}
    return fill(TEMPLATE, values, "Made by scripts/build_drills.py from scripts/drills_page.html and results/reliability/stub/.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_drills.py")


if __name__ == "__main__":
    raise SystemExit(main())
