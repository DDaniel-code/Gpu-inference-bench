"""Read the cases in rules_test.yaml: one line per signal becomes one reading per tick.

The notation looks like the one of `promtool test rules` and counts differently: here `1x5` is
five ticks with the value 1, there it is the value 1 followed by five more. `to_prometheus.py`
writes every value out when it hands the cases to promtool, so the difference cannot cause an
error there.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

CASES = Path(__file__).resolve().parent / "rules_test.yaml"
# upper bounds of the histograms in the cases: the ones the stub server uses (a test keeps them equal)
BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]


def load(path: Path = CASES) -> list[dict]:
    return yaml.safe_load(Path(path).read_text())


def expand(key: str, text: str) -> list:
    """One signal of a case, tick by tick (the notation is explained in rules_test.yaml)."""
    out: list = []
    if key == "procs":
        for states, n in re.findall(r"([A-Z]+) x(\d+)", text):
            out += [{str(100 + i): {"name": f"p{i}", "state": s, "cpu_s": 0.0} for i, s in enumerate(states)}] * int(n)
        return out
    bounds = BUCKETS + [float("inf")]
    cum, total, count = [0.0] * len(bounds), 0.0, 0
    for part in text.split():
        body, n = part.rsplit("x", 1)
        for k in range(int(n)):
            if "*" in body:                                   # histogram: value*observations
                value, obs = (float(x) for x in body.split("*"))
                for i, bound in enumerate(bounds):
                    if value <= bound:
                        cum[i] += obs
                total, count = total + value * obs, count + obs
                out.append({"le": bounds, "cum": list(cum), "sum": total, "count": count})
            elif "+" in body:                                 # counter: start+step, or +step to go on
                start, step = body.split("+")
                out.append(float(start) if start and k == 0 else out[-1] + float(step))
            else:
                out.append(None if body == "_" else float(body))
    return out


def series(case: dict) -> list[dict]:
    """The rows of a case, as the collector would have recorded them."""
    columns = {key: expand(key, text) for key, text in case["series"].items()}
    length = {len(v) for v in columns.values()}
    if len(length) != 1:
        raise ValueError(f"signals of different length in case {case.get('case')!r}: { {k: len(v) for k, v in columns.items()} }")
    step = case.get("interval_s", 1)
    return [{"t": i * step, **{key: values[i] for key, values in columns.items()}} for i in range(length.pop())]
