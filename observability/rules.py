"""Judge a recorded series with the objectives and alert rules in rules.yaml.

    python -m observability.rules run/series.jsonl [--requests run/requests.jsonl --requests-start UNIX]

prints every alert with the time it fired and resolved, and how far each objective was met. The
same functions are used on a series while it is being recorded.

An alert is `pending` from the first tick at which all conditions of its rule hold, `firing` once
they have held for `for_s` seconds without a break, and resolved at the first tick at which one of
them no longer holds. That is how Prometheus treats alert rules, so the rules can later be moved to
it without changing their meaning.
"""
from __future__ import annotations

import argparse
import json
import operator
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from . import promtext
from .collector import read_series

RULES = Path(__file__).resolve().parent / "rules.yaml"
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
QUANTILES = {"p50": 0.5, "p95": 0.95, "p99": 0.99}


@dataclass
class Alert:
    rule: str
    severity: str
    pending_at: float
    fired_at: float
    resolved_at: float | None      # None: still firing at the end of the series


REDUCTIONS = ("last", "min", "max", "avg", "increase", "rate", *QUANTILES)
CONDITION_KEYS = {"signal", "op", "value", "reduce", "window_s", "over", "missing"}
RULE_KEYS = {"name", "severity", "for_s", "all", "summary", "first_look"}


def check_condition(cond: dict, where: str) -> None:
    """The evaluator supports a small subset of what Prometheus can express (observability/README.md).
    Anything outside it is refused here, instead of being ignored and judged wrongly."""
    unknown = set(cond) - CONDITION_KEYS
    if unknown:
        raise ValueError(f"{where}: unsupported key(s) {sorted(unknown)}")
    if not {"signal", "op", "value"} <= set(cond):
        raise ValueError(f"{where}: a condition needs signal, op and value")
    if cond["op"] not in OPS:
        raise ValueError(f"{where}: unsupported comparison {cond['op']!r}")
    reduce = cond.get("reduce", "last")
    if reduce not in REDUCTIONS:
        raise ValueError(f"{where}: unsupported reduction {reduce!r}")
    if reduce != "last" and not cond.get("window_s"):
        raise ValueError(f"{where}: reduction {reduce!r} needs window_s")
    if not isinstance(cond["value"], (int, float)) or isinstance(cond["value"], bool):
        raise ValueError(f"{where}: value must be a number")


def validate(config: dict) -> dict:
    for rule in config.get("rules", []):
        where = f"rule {rule.get('name', '?')}"
        if set(rule) - RULE_KEYS or not {"name", "severity", "all"} <= set(rule):
            raise ValueError(f"{where}: needs name, severity and all; unsupported key(s) {sorted(set(rule) - RULE_KEYS)}")
        if rule["severity"] not in ("page", "warn"):
            raise ValueError(f"{where}: severity must be page or warn")
        for cond in rule["all"]:
            check_condition(cond, where)
    for slo in config.get("slos", []):
        check_condition(slo["good"], f"objective {slo.get('name', '?')}")
    return config


def load(path: Path = RULES) -> dict:
    return validate(yaml.safe_load(Path(path).read_text()))


def derive(rows: list[dict]) -> list[dict]:
    """Add the signals that are computed from others. Rows are not changed in place."""
    out = []
    for row in rows:
        r = dict(row)
        if "in_flight" not in r:
            r["in_flight"] = None if r.get("running") is None or r.get("waiting") is None else r["running"] + r["waiting"]
        if r.get("procs") is not None:
            r["procs_blocked"] = sum(1 for p in r["procs"].values() if p["state"] == "D")
        out.append(r)
    return out


def merge_requests(rows: list[dict], records: list[dict], t_origin: float) -> list[dict]:
    """Add what the callers saw to a series: client_done and client_errors, the number of requests
    that had ended (and had failed) by each tick. `records` are the load generator's, whose times
    count from `t_origin` (unix)."""
    ends = sorted((t_origin + q["t_start"] + (q.get("e2e_s") or 0.0), 0 if q["ok"] else 1) for q in records)
    out, i, done, errors = [], 0, 0, 0
    for row in rows:
        while i < len(ends) and ends[i][0] <= row["t"]:
            done, errors, i = done + 1, errors + ends[i][1], i + 1
        out.append({**row, "client_done": done, "client_errors": errors})
    return out


def reduced(rows: list[dict], i: int, signal: str, reduce: str, window_s: float) -> float | None:
    """The value of one signal at tick i, reduced over the ticks of the last `window_s` seconds."""
    now = rows[i]["t"]
    if reduce == "last":
        return rows[i].get(signal)
    j = i
    while j > 0 and now - rows[j - 1]["t"] <= window_s:
        j -= 1
    window = rows[j:i + 1]
    if reduce in ("min", "max", "avg"):
        values = [r[signal] for r in window if r.get(signal) is not None]
        if not values:
            return None
        return {"min": min, "max": max, "avg": lambda v: sum(v) / len(v)}[reduce](values)
    # the rest compare the newest reading with the oldest one in the window
    known = [r for r in window if r.get(signal) is not None]
    if len(known) < 2:
        return None
    first, last = known[0], known[-1]
    if reduce in ("increase", "rate"):
        # a counter that goes down has started again from zero (the server was restarted): what it
        # shows after that is counted in full, as Prometheus does
        values = [r[signal] for r in known]
        grown = sum(b - a if b >= a else b for a, b in zip(values, values[1:]))
        return grown if reduce == "increase" else grown / (last["t"] - first["t"])
    if reduce in QUANTILES:
        a, b = first[signal], last[signal]
        if a["le"] != b["le"] or b["count"] < a["count"]:
            a = {"cum": [0.0] * len(b["cum"])}
        return promtext.quantile(QUANTILES[reduce], b["le"], [y - x for x, y in zip(a["cum"], b["cum"])])
    raise ValueError(f"unknown reduction {reduce!r}")


def holds(rows: list[dict], i: int, cond: dict) -> bool | None:
    """Whether a condition holds at tick i; None when its signal could not be read."""
    reduce, window = cond.get("reduce", "last"), float(cond.get("window_s", 0))
    value = reduced(rows, i, cond["signal"], reduce, window)
    if value is not None and "over" in cond:
        base = reduced(rows, i, cond["over"], reduce, window)
        value = None if not base else value / base
    if value is None:
        return cond.get("missing")
    return OPS[cond["op"]](value, cond["value"])


def evaluate(rows: list[dict], rules: list[dict]) -> list[Alert]:
    rows = derive(rows)
    alerts = []
    for rule in rules:
        pending_since, firing = None, None
        for i, row in enumerate(rows):
            true = all(holds(rows, i, c) for c in rule["all"])
            if true and pending_since is None:
                pending_since = row["t"]
            if true and firing is None and row["t"] - pending_since >= rule.get("for_s", 0):
                firing = Alert(rule["name"], rule["severity"], pending_since, row["t"], None)
                alerts.append(firing)
            if not true:
                if firing is not None:
                    firing.resolved_at = row["t"]
                pending_since, firing = None, None
    return sorted(alerts, key=lambda a: (a.fired_at, a.rule))


def slo_report(rows: list[dict], slos: list[dict]) -> list[dict]:
    """For each objective: the share of ticks at which it was good, among the ticks at which it could be judged."""
    rows = derive(rows)
    out = []
    for slo in slos:
        judged = [h for h in (holds(rows, i, slo["good"]) for i in range(len(rows))) if h is not None]
        share = sum(judged) / len(judged) if judged else None
        out.append({"name": slo["name"], "objective": slo["objective"], "ticks_judged": len(judged),
                    "good_share": None if share is None else round(share, 4),
                    "met": None if share is None else share >= slo["objective"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series", type=Path)
    ap.add_argument("--rules", type=Path, default=RULES)
    ap.add_argument("--requests", type=Path, help="requests.jsonl of the load generator, for the callers' view of errors")
    ap.add_argument("--requests-start", type=float, help="unix time at which that load started (summary.json: started_unix)")
    args = ap.parse_args()
    rows, config = read_series(args.series), load(args.rules)
    if args.requests:
        records = [json.loads(line) for line in args.requests.read_text().splitlines() if line.strip()]
        rows = merge_requests(rows, records, args.requests_start)
    alerts = evaluate(rows, config["rules"])
    print(json.dumps({"ticks": len(rows), "alerts": [asdict(a) for a in alerts], "slos": slo_report(rows, config["slos"])}, indent=2))
    return 1 if any(a.severity == "page" for a in alerts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
