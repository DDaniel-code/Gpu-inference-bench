"""From open-loop runs at several rates to a number of cards.

    python -m capacity.plan --runs results/capacity/stub/rate-*            # which rates kept the promise
    python -m capacity.plan --runs DIR/rate-* --demand 40 --spare 1        # and the cards for 40 requests a second
    python -m capacity.plan --runs DIR/rate-* --write DIR                  # write DIR/report.json and report.md

A run is a directory written by gpubench/openloop.py (summary.json, requests.jsonl): requests were
due at fixed times and waiting is counted from the due time, so a server that falls behind cannot
hide it. Each run is judged against the promise in capacity/promise.yaml:

  kept        the promise held over the whole run and over its last third, and the server was not
              falling behind. The last third is judged by itself because a server that is falling
              behind gets worse as the run goes on: the whole run can still look acceptable when
              its end no longer is.
  falling behind   the median answer of the last third took more than 1.5 times as long as that of
              the first third. Above its limit a server's queue grows for as long as the load
              lasts, so a short run can end before any waiting time has passed the promise; a run
              in which the wait is still growing has shown no rate that can be held.
  kept rate   the highest rate that kept the promise with every lower measured rate keeping it too
  broke rate  the lowest rate that did not keep it

The true limit lies between the two; nothing is interpolated. Rates are the measured ones (requests
that were due, over the seconds they were due in), not the ones asked for.

Cards for a demand: demand / kept rate, rounded up, plus spare cards that carry the load while one
card is being restarted. This assumes that requests are spread evenly over the cards, which nothing
in this repository has measured.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TERMS = ("unanswered", "first_token", "answer")
# A server that keeps up answers as fast at the end of a run as at its start. The limit is a choice:
# the real runs that kept the promise are at 0.85 to 1.03, the first that did not at 1.87 and 2.83, the stub above its limit at 2 and more.
DRIFT_LIMIT = 1.5


def median(values: list[float]) -> float | None:
    v = sorted(values)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


def drift(records: list[dict], duration_s: float) -> float | None:
    """Median answer time of the requests due in the last third, over that of the first third."""
    part = lambda lo, hi: median([r["e2e_from_due_s"] for r in records if r["ok"] and lo <= r["t_due"] < hi])  # noqa: E731
    first, last = part(0.0, duration_s / 3), part(duration_s * 2 / 3, float("inf"))
    return None if not first or last is None else round(last / first, 3)


def load_promise(path: Path | None = None) -> dict:
    p = yaml.safe_load((path or HERE / "promise.yaml").read_text())["promise"]
    for key in ("first_token_s", "answer_s", "share", "unanswered"):
        if not isinstance(p.get(key), (int, float)) or p[key] <= 0:
            raise ValueError(f"promise.{key} must be a positive number")
    if p["share"] > 1 or p["unanswered"] >= 1:
        raise ValueError("promise.share and promise.unanswered are shares between 0 and 1")
    return p


def shares(records: list[dict], promise: dict) -> dict:
    """Shares of all requests, answered or not: a request without an answer was not in time."""
    n = len(records)
    if n == 0:
        return {"requests": 0, "unanswered": None, "first_token": None, "answer": None}
    ok = [r for r in records if r["ok"]]
    return {
        "requests": n,
        "unanswered": round(1 - len(ok) / n, 4),
        "first_token": round(sum(r["ttft_from_due_s"] <= promise["first_token_s"] for r in ok) / n, 4),
        "answer": round(sum(r["e2e_from_due_s"] <= promise["answer_s"] for r in ok) / n, 4),
    }


def broken(s: dict, promise: dict) -> list[str]:
    """The terms of the promise that these shares do not meet."""
    if not s["requests"]:
        return list(TERMS)
    out = ["unanswered"] if s["unanswered"] > promise["unanswered"] else []
    return out + [t for t in ("first_token", "answer") if s[t] < promise["share"]]


def judge(records: list[dict], duration_s: float, promise: dict) -> dict:
    """One run against the promise: the whole run, and the requests due in its last third."""
    if any(r.get("t_due") is None for r in records):
        raise ValueError("not an open-loop run: a request has no due time")
    late = [r for r in records if r["t_due"] >= duration_s * 2 / 3]
    whole, end = shares(records, promise), shares(late, promise)
    why = [f"{t} (whole run)" for t in broken(whole, promise)] + [f"{t} (last third)" for t in broken(end, promise)]
    slower = drift(records, duration_s)
    if slower is not None and slower > DRIFT_LIMIT:
        why.append("falling behind")
    return {"rate": round(len(records) / duration_s, 3) if duration_s else None, "kept": not why, "why": why,
            "whole": whole, "last_third": end, "end_over_start": slower}


def read_run(path: Path, promise: dict) -> dict:
    summary = json.loads((path / "summary.json").read_text())
    records = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines() if line.strip()]
    if len(records) != summary["requests"]:
        raise ValueError(f"{path}: {len(records)} records, the summary says {summary['requests']}")
    out = judge(records, float(summary["schedule"]["duration_s"]), promise)
    out.update(asked_rate=summary["schedule"].get("rate"), seconds=summary["schedule"]["duration_s"],
               prompt=summary.get("prompt"), output_tokens=summary.get("output_tokens"), model=summary.get("model"),
               first_token_p95_s=summary["ttft_from_due_s"]["p95"], answer_p95_s=summary["e2e_from_due_s"]["p95"],
               peak_in_flight=summary.get("peak_in_flight"), output_tok_s=summary.get("output_tok_s"))
    return out


def bracket(runs: list[dict]) -> dict:
    """The kept rate and the broke rate of runs of one request shape on one server."""
    shapes = {(r.get("model"), r.get("prompt"), r.get("output_tokens")) for r in runs}
    if len(shapes) > 1:
        raise ValueError(f"runs of different request shapes cannot be compared: {sorted(map(str, shapes))}")
    ordered = sorted(runs, key=lambda r: r["rate"])
    kept = None
    for r in ordered:
        if not r["kept"]:
            break
        kept = r["rate"]
    broke = next((r["rate"] for r in ordered if not r["kept"]), None)
    # a rate that kept the promise above one that broke it: the measurement is not consistent, and the plan does not use it
    odd = [r["rate"] for r in ordered if r["kept"] and broke is not None and r["rate"] > broke]
    return {"kept_rate": kept, "broke_rate": broke, "kept_above_broken": odd}


def cards(demand: float, kept_rate: float | None, spare: int = 1) -> dict | None:
    """Cards for `demand` requests a second when one card keeps the promise at `kept_rate`."""
    if demand <= 0 or spare < 0:
        raise ValueError("demand must be positive and spare not negative")
    if not kept_rate:
        return None                       # no measured rate kept the promise: no plan
    need = math.ceil(demand / kept_rate - 1e-9)
    return {"demand": demand, "to_keep_the_promise": need, "spare": spare, "cards": need + spare,
            "share_of_kept_rate_used": round(demand / (need * kept_rate), 3)}


def peak_rate(cells, gpu: str, model: str, prompt: str, engine: str = "vllm") -> dict | None:
    """The number a plan from peak throughput would use: the largest output rate of the closed-loop
    table (results/summary/cells.csv), as requests a second. `cells` is that table as a DataFrame."""
    d = cells[(cells.gpu == gpu) & (cells.model == model) & (cells.prompt == prompt) & (cells.engine == engine) & (cells.status == "ok")]
    if d.empty:
        return None
    best = d.loc[d.agg_tok_s_mean.idxmax()]
    return {"rate": round(float(best.agg_tok_s_mean / best.output_tokens_mean), 2), "concurrency": int(best.concurrency),
            "output_tok_s": round(float(best.agg_tok_s_mean), 1), "first_token_p95_s": round(float(best.ttft_p95_s), 3),
            "answer_p95_s": round(float(best.e2e_p95_s), 3)}


def report(paths: list[Path], promise: dict, demand: float | None = None, spare: int = 1) -> dict:
    runs = sorted((read_run(p, promise) | {"run": p.name} for p in paths), key=lambda r: r["rate"])
    out = {"promise": promise, "runs": runs, **bracket(runs)}
    if demand is not None:
        out["plan"] = cards(demand, out["kept_rate"], spare)
    return out


def markdown(rep: dict) -> str:
    p = rep["promise"]
    pct = lambda x: "none" if x is None else f"{100 * x:.1f} %"  # noqa: E731
    lines = [f"Promise: first token within {p['first_token_s']:g} s and whole answer within {p['answer_s']:g} s for "
             f"{100 * p['share']:g} % of the requests, at most {100 * p['unanswered']:g} % unanswered.", "",
             "| Requests a second | Seconds | Requests | Unanswered | First token in time | Answer in time | Answer in time, last third | Answer time, end over start | Promise |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["runs"]:
        w = r["whole"]
        lines.append(f"| {r['rate']:.2f} | {r['seconds']:g} | {w['requests']:,} | {pct(w['unanswered'])} | {pct(w['first_token'])} | "
                     f"{pct(w['answer'])} | {pct(r['last_third']['answer'])} | {'none' if r['end_over_start'] is None else format(r['end_over_start'], '.2f')} | "
                     f"{'kept' if r['kept'] else 'broken: ' + ', '.join(r['why'])} |")
    kept, broke = rep["kept_rate"], rep["broke_rate"]
    lines += ["", "Kept rate: " + ("none of the measured rates" if kept is None else f"{kept:.2f} requests a second") +
              "; broke rate: " + ("not reached, so the limit is not known" if broke is None else f"{broke:.2f}") + "."]
    if rep["kept_above_broken"]:
        lines.append("Not consistent: the promise was kept at " + ", ".join(f"{x:.2f}" for x in rep["kept_above_broken"]) + ", above a rate that broke it.")
    plan = rep.get("plan")
    if plan:
        lines.append(f"For {plan['demand']:g} requests a second: {plan['to_keep_the_promise']} cards to keep the promise, "
                     f"{plan['cards']} with {plan['spare']} spare.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="directories written by gpubench.openloop")
    ap.add_argument("--promise", type=Path, default=None, help="default: capacity/promise.yaml")
    ap.add_argument("--demand", type=float, default=None, help="requests a second to plan for")
    ap.add_argument("--spare", type=int, default=1, help="cards beyond those that keep the promise")
    ap.add_argument("--write", type=Path, default=None, help="directory for report.json and report.md")
    a = ap.parse_args()
    rep = report(a.runs, load_promise(a.promise), a.demand, a.spare)
    text = markdown(rep)
    if a.write:
        a.write.mkdir(parents=True, exist_ok=True)
        (a.write / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
        (a.write / "report.md").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
