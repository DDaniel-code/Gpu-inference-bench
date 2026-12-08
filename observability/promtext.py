"""Read the Prometheus text format, as served at /metrics, without any dependency.

Only what a scrape needs: samples with their labels, and histograms put back together from their
`_bucket`, `_sum` and `_count` lines. Comment lines and timestamps are ignored.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class Sample:
    name: str
    labels: tuple[tuple[str, str], ...]
    value: float

    def label(self, key: str) -> str | None:
        return dict(self.labels).get(key)


def parse(text: str) -> list[Sample]:
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = LINE.match(line)
        if not m:
            raise ValueError(f"not a metric line: {raw[:120]!r}")
        labels = tuple((k, v.replace('\\"', '"').replace("\\\\", "\\")) for k, v in LABEL.findall(m.group(2) or ""))
        out.append(Sample(m.group(1), labels, _number(m.group(3))))
    return out


def _number(text: str) -> float:
    low = text.lower()
    if low in ("+inf", "inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    return float(text)                       # also reads "NaN"


def total(samples: list[Sample], name: str, **labels: str) -> float | None:
    """Sum of all samples of a metric that carry the given labels (None if there is none). A counter
    may appear with or without the `_total` ending, depending on the client library's version."""
    found = [s.value for s in samples if s.name in (name, f"{name}_total") and all(s.label(k) == v for k, v in labels.items())]
    return sum(found) if found else None


def histogram(samples: list[Sample], name: str) -> dict | None:
    """{'le': upper bounds, 'cum': cumulative counts, 'sum', 'count'} summed over all label sets."""
    buckets: dict[float, float] = {}
    for s in samples:
        if s.name == f"{name}_bucket":
            le = _number(s.label("le"))
            buckets[le] = buckets.get(le, 0.0) + s.value
    if not buckets:
        return None
    bounds = sorted(buckets)
    return {"le": bounds, "cum": [buckets[b] for b in bounds],
            "sum": total(samples, f"{name}_sum") or 0.0, "count": buckets[bounds[-1]]}


def quantile(q: float, le: list[float], counts: list[float]) -> float | None:
    """The q-quantile of a histogram given cumulative counts per upper bound, the way Prometheus
    estimates it: linear inside the bucket that holds the rank; the highest finite bound if the rank
    falls into the +Inf bucket. `counts` may be the difference of two scrapes."""
    if not counts or counts[-1] <= 0:
        return None
    rank = q * counts[-1]
    for i, (bound, cum) in enumerate(zip(le, counts)):
        if cum >= rank:
            if math.isinf(bound):
                return le[i - 1] if i else None
            lower, below = (le[i - 1], counts[i - 1]) if i else (0.0, 0.0)
            return bound if cum == below else lower + (bound - lower) * (rank - below) / (cum - below)
    return None
