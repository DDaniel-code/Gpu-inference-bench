"""Build the data of docs/drills.html from the recorded fault drills.

    python scripts/build_drills.py            # write docs/data/drills-data.js
    python scripts/build_drills.py --check    # fail if the file is not what the records give

Everything comes from results/reliability/stub/ (incidents.jsonl and report.json, written by
`python -m reliability.drills`). Numbers that the page prints are formatted here, once.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "reliability" / "stub"
OUT = ROOT / "docs" / "data" / "drills-data.js"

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


def text(data: dict) -> str:
    return ("/* Generated by scripts/build_drills.py from results/reliability/stub/. Do not edit. */\n"
            "window.DRILLS_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = text(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print("docs/data/drills-data.js is out of date: run scripts/build_drills.py")
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted) / 1000:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
