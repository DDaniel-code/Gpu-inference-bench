"""Ask promtool whether Prometheus agrees with rules.py, and write down what it said.

    python -m observability.promtool_check --promtool PATH/promtool [--write]

Runs `promtool check rules` on the translated rule file and `promtool test rules` on the cases
(observability/to_prometheus.py). Then it runs the controls: translations that are wrong on
purpose, which promtool must reject in the cases named for them. The result is printed, and with
--write it is kept in results/observability/promtool.md.

promtool reads a few small files and starts no server. It needs a Linux x86-64 machine with the
release from observability/fetch_prometheus.py.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import cases as cases_mod
from . import rules as rules_mod
from . import to_prometheus as prom

RESULT = Path(__file__).resolve().parent.parent / "results" / "observability" / "promtool.md"
FAILURE = re.compile(r"^\s*name: (?P<name>.*?),?\s*\n\s*alertname: (?P<alert>\w+), time: (?P<time>\w+)", re.M)


def failures(output: str) -> list[dict]:
    """The checks that promtool reports as failed: case name, alert, time."""
    return [m.groupdict() for m in FAILURE.finditer(output)]


def spans(failed: list[dict]) -> list[tuple[str, str]]:
    """Failed checks per case, in the order promtool reported them: 'at 13s', or 'at 10 ticks, 35s to 44s'."""
    times: dict[str, list[str]] = {}
    for f in failed:
        times.setdefault(f["name"], []).append(f["time"])
    return [(name, f"at {t[0]}" if len(t) == 1 else f"at {len(t)} ticks, {t[0]} to {t[-1]}") for name, t in times.items()]


def run(promtool: str, *args: str, cwd: Path) -> tuple[int, str]:
    done = subprocess.run([promtool, *args], cwd=cwd, capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def check(promtool: str, work: Path) -> dict:
    config, case_list = rules_mod.load(), cases_mod.load()
    work.mkdir(parents=True, exist_ok=True)
    code, text = run(promtool, "--version", cwd=work)
    result = {"promtool": text.splitlines()[0].strip() if text.strip() else "?", "rules": len(config["rules"]), "cases": len(case_list)}

    main = work / "main"
    names = prom.write(main, config, case_list)
    result["checks"] = sum(len(t["alert_rule_test"]) for f in prom.test_files(case_list, config).values() for t in f["tests"])
    code, text = run(promtool, "check", "rules", "alerts.yml", cwd=main)
    result["check_rules_ok"] = code == 0
    code, text = run(promtool, "test", "rules", *names, cwd=main)
    result["tests_ok"], result["tests_failed"] = code == 0, failures(text)

    result["controls"] = []
    for name, control in prom.CONTROLS.items():
        d = work / name
        names = prom.write(d, config, case_list, control=name)
        code, text = run(promtool, "test", "rules", *names, cwd=d)
        failed = failures(text)
        must = control["must_fail"] or [f"{case_list[0]['rule']}: {case_list[0]['case']}"]
        result["controls"].append({"name": name, "what": control["what"], "rejected": code != 0, "failed": failed,
                                   "as_expected": code != 0 and sorted({f["name"] for f in failed}) == sorted(must)})
    result["ok"] = result["check_rules_ok"] and result["tests_ok"] and all(c["as_expected"] for c in result["controls"])
    return result


def report(result: dict, day: str) -> str:
    yes = lambda ok: "yes" if ok else "**NO**"
    lines = [
        "# Does Prometheus agree with rules.py?", "",
        "Written by `python -m observability.promtool_check --write`. Do not edit.", "",
        f"- Checked on {day} with `{result['promtool']}`, the release pinned in `observability/fetch_prometheus.py`.",
        f"- `promtool check rules` accepts the translated rule file ({result['rules']} rules): {yes(result['check_rules_ok'])}.",
        f"- `promtool test rules`: Prometheus has each alert firing at exactly the ticks at which `rules.py` has it firing, "
        f"in all {result['cases']} cases ({result['checks']:,} checks): {yes(result['tests_ok'])}.",
    ]
    for name, when in spans(result["tests_failed"]):
        lines.append(f"  - differs: {name} ({when})")
    lines += ["", "Controls: translations that are wrong on purpose. promtool must reject each, in the cases named and in no other.", "",
              "| Control | What is wrong in it | Rejected | Where Prometheus differed | As expected |", "|---|---|---|---|---|"]
    for c in result["controls"]:
        where = "; ".join(f"{name} ({when})" for name, when in spans(c["failed"])) or "nowhere"
        lines.append(f"| `{c['name']}` | {c['what']} | {yes(c['rejected'])} | {where} | {yes(c['as_expected'])} |")
    lines += ["", "What this does not show: the cases are short, regular series written by hand, one sample per tick. A live",
              "Prometheus scrapes at its own moments and evaluates at its own interval; that has not been compared.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--promtool", required=True, help="path of the promtool binary")
    ap.add_argument("--write", action="store_true", help=f"keep the result in {RESULT.relative_to(RESULT.parents[2])}")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = check(str(Path(args.promtool).resolve()), Path(tmp))
    text = report(result, time.strftime("%Y-%m-%d", time.gmtime()) + " (UTC)")
    print(text)
    if args.write:
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
