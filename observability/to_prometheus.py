"""Write rules.yaml as a Prometheus alert rule file, and the cases of rules_test.yaml as unit
tests for `promtool test rules`, so that Prometheus can be asked whether it agrees with rules.py.

    python -m observability.to_prometheus --out DIR      # alerts.yml and alerts_test_<interval>.yml
    promtool check rules DIR/alerts.yml
    promtool test rules DIR/alerts_test_*.yml
    python -m observability.to_prometheus --check        # is observability/prometheus/alerts.yml current?

Every signal of the collector becomes a series `gpubench_<signal>` without labels: the collector
would have to serve its signals under these names for Prometheus to scrape them. The tests state,
for every tick of every case, whether rules.py has the alert firing. A test that fails is therefore
a difference between the two evaluators, not a wrong rule.

How a condition is written in PromQL, and why (observability/README.md has the table):

- A window of W seconds becomes the range `[W + scrape interval]`. A Prometheus range is open on
  its older side, so `[5s]` over one sample a second holds five samples that span four seconds.
  rules.py takes every reading at most W seconds old, which is six readings that span five.
- A reading that failed is written `stale`: a series that leaves a scrape is stale at once, and so
  it is absent for the rule, as in rules.py. (`_`, a sample that is merely missing, would let
  Prometheus go on using the last value for five minutes.)
- A ratio is `a / (b > 0)`: without the filter Prometheus divides by zero and gets +Inf, which is
  larger than any threshold. rules.py has no value there.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import cases as cases_mod
from . import rules as rules_mod

HERE = Path(__file__).resolve().parent
RULE_FILE = HERE / "prometheus" / "alerts.yml"
PREFIX = "gpubench_"
OVER_TIME = {"min": "min_over_time", "max": "max_over_time", "avg": "avg_over_time"}
HEADER = ("# Generated from observability/rules.yaml by observability/to_prometheus.py. Do not edit.\n"
          "# Ranges are the rule's window plus one scrape interval ({scrape}): see that file for the reason.\n")


def duration(seconds: float) -> str:
    """A number of seconds in Prometheus's notation: 5 -> 5s, 0.5 -> 500ms."""
    ms = round(seconds * 1000)
    if ms <= 0 or abs(ms - seconds * 1000) > 1e-6:
        raise ValueError(f"not a duration in whole milliseconds: {seconds!r}")
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


def number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def reduction(signal: str, reduce: str, window_s: float, scrape_s: float) -> str:
    name = PREFIX + signal
    if reduce == "last":
        return name
    span = duration(window_s + scrape_s)
    if reduce in OVER_TIME:
        return f"{OVER_TIME[reduce]}({name}[{span}])"
    if reduce in ("increase", "rate"):
        return f"{reduce}({name}[{span}])"
    if reduce in rules_mod.QUANTILES:
        return f"histogram_quantile({rules_mod.QUANTILES[reduce]}, rate({name}_bucket[{span}]))"
    raise ValueError(f"unknown reduction {reduce!r}")


def expression(cond: dict, scrape_s: float = 1.0) -> str:
    """One condition as a PromQL expression that returns a sample when the condition holds."""
    if cond.get("missing"):
        raise ValueError("a condition with `missing: true` is not translated (it needs absent(), and no rule uses it)")
    reduce, window = cond.get("reduce", "last"), float(cond.get("window_s", 0))
    left = reduction(cond["signal"], reduce, window, scrape_s)
    if "over" in cond:
        if reduce in rules_mod.QUANTILES:
            raise ValueError("a ratio of two quantiles is not translated")
        left = f"{left} / ({reduction(cond['over'], reduce, window, scrape_s)} > 0)"
    return f"{left} {cond['op']} {number(cond['value'])}"


def alert(rule: dict, scrape_s: float = 1.0) -> dict:
    parts = [expression(c, scrape_s) for c in rule["all"]]
    out = {"alert": rule["name"], "expr": parts[0] if len(parts) == 1 else " and ".join(f"({p})" for p in parts)}
    if rule.get("for_s"):
        out["for"] = duration(rule["for_s"])
    out["labels"] = {"severity": rule["severity"]}
    out["annotations"] = annotations(rule)
    return out


def annotations(rule: dict) -> dict:
    return {key: rule[key] for key in ("summary", "first_look") if rule.get(key)}


def rule_file(config: dict, scrape_s: float = 1.0) -> dict:
    """The objectives (`slos`) are not translated: the share of good ticks has no counterpart."""
    return {"groups": [{"name": "gpubench", "rules": [alert(r, scrape_s) for r in config["rules"]]}]}


def rule_file_text(config: dict, scrape_s: float = 1.0) -> str:
    return HEADER.format(scrape=duration(scrape_s)) + dump(rule_file(config, scrape_s))


def dump(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000)


# ---------- the cases as promtool unit tests ----------

def values(column: list) -> str:
    """Readings as promtool `values`: every one written out, equal neighbours as `v v v`, never the
    `axn` short form (see cases.py). A reading that failed is `stale`."""
    return " ".join("stale" if v is None else number(v) for v in column)


def input_series(rows: list[dict]) -> list[dict]:
    """Every signal of the rows as a series, histograms as one series per bucket."""
    rows = rules_mod.derive(rows)
    out = []
    for key in sorted({k for r in rows for k in r} - {"t", "procs"}):
        column = [r.get(key) for r in rows]
        sample = next((v for v in column if v is not None), None)
        if isinstance(sample, dict):                          # a histogram
            for i, bound in enumerate(sample["le"]):
                le = "+Inf" if bound == float("inf") else number(bound)
                out.append({"series": f'{PREFIX}{key}_bucket{{le="{le}"}}', "values": values([None if h is None else h["cum"][i] for h in column])})
        elif sample is not None:                              # a signal that was never read has no series
            out.append({"series": PREFIX + key, "values": values(column)})
    return out


def firing(rows: list[dict], rule: dict) -> list[bool]:
    """For every tick, whether rules.py has the rule's alert firing."""
    alerts = rules_mod.evaluate(rows, [rule])
    return [any(a.fired_at <= r["t"] and (a.resolved_at is None or r["t"] < a.resolved_at) for a in alerts) for r in rows]


def unit_test(case: dict, rule: dict) -> dict:
    rows = cases_mod.series(case)
    expected = {"exp_labels": {"severity": rule["severity"]}, "exp_annotations": annotations(rule)}
    checks = [{"eval_time": "0s" if r["t"] == 0 else duration(r["t"]), "alertname": rule["name"], "exp_alerts": [expected] if on else []}
              for r, on in zip(rows, firing(rows, rule))]
    return {"name": f"{case['rule']}: {case['case']}", "interval": duration(case.get("interval_s", 1)),
            "input_series": input_series(rows), "alert_rule_test": checks}


def test_files(case_list: list[dict], config: dict, rule_file_name: str = "alerts.yml") -> dict[str, dict]:
    """One promtool test file per tick interval of the cases, because a file has one evaluation
    interval and the rules must be evaluated at every tick. Keyed by file name."""
    by_name = {r["name"]: r for r in config["rules"]}
    files: dict[str, dict] = {}
    for case in case_list:
        step = duration(case.get("interval_s", 1))
        f = files.setdefault(f"alerts_test_{step}.yml", {"rule_files": [rule_file_name], "evaluation_interval": step, "tests": []})
        f["tests"].append(unit_test(case, by_name[case["rule"]]))
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, help="directory for alerts.yml and the promtool test files")
    ap.add_argument("--scrape-interval", type=float, default=1.0, help="seconds between two scrapes (default 1, the collector's tick)")
    ap.add_argument("--check", action="store_true", help=f"fail if {RULE_FILE.relative_to(HERE.parent)} is not what would be written now")
    args = ap.parse_args()
    config = rules_mod.load()
    text = rule_file_text(config, args.scrape_interval)
    if args.check:
        if not RULE_FILE.exists() or RULE_FILE.read_text() != text:
            print(f"{RULE_FILE.relative_to(HERE.parent)} is not current: run python -m observability.to_prometheus --out observability/prometheus", file=sys.stderr)
            return 1
        return 0
    if not args.out:
        ap.error("--out or --check")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "alerts.yml").write_text(text)
    files = test_files(cases_mod.load(), config)
    if args.out.resolve() == RULE_FILE.parent:                # the tests are long and are not kept in the repository
        print(f"{len(config['rules'])} rules -> {RULE_FILE.relative_to(HERE.parent)}")
        return 0
    for name, content in files.items():
        (args.out / name).write_text(dump(content))
    checks = sum(len(t["alert_rule_test"]) for f in files.values() for t in f["tests"])
    print(f"{len(config['rules'])} rules, {sum(len(f['tests']) for f in files.values())} cases, {checks} checks in {len(files)} test file(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
