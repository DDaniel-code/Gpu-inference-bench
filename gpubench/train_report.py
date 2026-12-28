"""The records of the train-from-scratch module, set against what docs/PLAN_TRAIN.md expected.

    python -m gpubench.train_report --raw results/raw_train            # writes report.json and report.md there

--raw holds one directory per job, as gpubench/train_run.py wrote it: a40, a100, h200 (the main run
and the timed pieces of a card), a40-again (the same run a second time), a40-32bit (the run with
32-bit arithmetic). Jobs that are not there are left out, and every table says which it covers.

Checks       what the plan says to check first: the first loss, the loss at the step the plan names,
             the checksums that have to be the same in every job, how busy the card was, whether the
             timed piece with the main run's setting agrees with the main run
Expected     every range the plan wrote down, next to what was measured, and whether it is inside
Levels       for each level of held-out loss: the evaluation at which a job first reached it
Same result  the held-out loss after the last step in every job, and how many tokens of every
             written sample agree between two jobs
Timed pieces every cell on every card

Speed is tokens per second of training. "Over the run" divides all tokens by all seconds of
training steps, the compiling in the first step included; "a usual step" is the median step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import train

MAIN = ("a40", "a100", "h200")                       # the jobs that are a card's run of the plan
OTHER = {"a40-again": "a40", "a40-32bit": "a40"}     # further jobs, and the job each is compared with
SMALLER = {"a100": "a40", "h200": "a100"}


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load(raw: Path) -> dict[str, dict]:
    """Every job directory under `raw` that has a main run or timed pieces."""
    runs = {}
    for job in (*MAIN, *OTHER):
        d = raw / job
        if not (d / "main" / "summary.json").exists() and not (d / "grid" / "cells.jsonl").exists():
            continue
        summary = d / "main" / "summary.json"
        samples = d / "main" / "samples.json"
        runs[job] = {"summary": json.loads(summary.read_text()) if summary.exists() else None,
                     "evals": lines(d / "main" / "evals.jsonl"), "cells": lines(d / "grid" / "cells.jsonl"),
                     "samples": json.loads(samples.read_text()) if samples.exists() else [],
                     "tokens": json.loads((d / "tokens.json").read_text()) if (d / "tokens.json").exists() else None}
    return runs


def done(run: dict | None) -> bool:
    return bool(run and run["summary"] and run["summary"]["status"] == "ok")


def cell(run: dict, precision: str, compiled: bool, batch: int) -> dict | None:
    return next((c for c in run["cells"] if (c["precision"], c["compiled"], c["batch"]) == (precision, compiled, batch)
                 and c["status"] == "ok"), None)


def ratio(run: dict, top: tuple, bottom: tuple) -> float | None:
    a, b = cell(run, *top), cell(run, *bottom)
    return round(a["tok_s"] / b["tok_s"], 3) if a and b else None


def lowest_level(run: dict) -> float | None:
    reached = [x["level"] for x in run["summary"]["levels"] if x.get("step")]
    return min(reached) if reached else None


def measured(runs: dict, plan: dict) -> dict[str, dict]:
    """What was measured for every expectation of the plan: {id: {card or "all": value}}."""
    t = plan["train"]
    main = (t["precision"], bool(t["compile"]), t["batch"])
    cards = {c: runs[c] for c in MAIN if c in runs}
    ok = {c: r for c, r in cards.items() if done(r)}
    out: dict[str, dict] = {e["id"]: {} for e in plan["expected"]}
    for c, r in cards.items():
        s = r["summary"]
        if s:
            if r["tokens"]:
                out["tokens"][c] = round(r["tokens"]["train"]["tokens"] / 1e6, 1)
            if "first_loss" in s:
                out["first_loss"][c] = s["first_loss"]
        if c in ok:
            out["speed"][c] = round(s["tok_s"] / 1000, 1)
            if SMALLER.get(c) in ok:
                out["against_smaller"][c] = round(s["tok_s"] / ok[SMALLER[c]]["summary"]["tok_s"], 3)
            out["busy"][c] = s.get("gpu_util_mean")
            out["memory"][c] = round(s["vram_peak_mib"] / 1024, 2) if s.get("vram_peak_mib") else None
            out["end_loss"][c] = s["final"]["loss"]
            out["level"][c] = lowest_level(r)
        out["mixed"][c] = ratio(r, main, ("32-bit", True, t["batch"]))
        out["compiled"][c] = ratio(r, main, (t["precision"], False, t["batch"]))
        out["batch_16"][c] = ratio(r, (t["precision"], True, 16), main)
        out["batch_256"][c] = ratio(r, (t["precision"], True, 256), main)
    if len(ok) >= 2:
        ends = [r["summary"]["final"]["loss"] for r in ok.values()]
        out["between_cards"]["all"] = round(max(ends) - min(ends), 5)
    if done(runs.get("a40-again")) and "a40" in ok:
        out["again"]["a40"] = round(abs(runs["a40-again"]["summary"]["final"]["loss"] - ok["a40"]["summary"]["final"]["loss"]), 5)
    if done(runs.get("a40-32bit")) and "a40" in ok:       # both evaluated with 32-bit arithmetic: two models, one way of evaluating
        out["full_precision"]["a40"] = round(abs(runs["a40-32bit"]["summary"]["final"]["loss_32bit"] - ok["a40"]["summary"]["final"]["loss_32bit"]), 5)
    return {k: {c: v for c, v in row.items() if v is not None} for k, row in out.items()}


def against(plan: dict, values: dict) -> list[dict]:
    """One row per expectation and card that has a measured value."""
    rows = []
    for e in plan["expected"]:
        for card, value in values[e["id"]].items():
            pair = e.get(card) or e.get("all")
            if pair is None:
                continue
            rows.append({"id": e["id"], "what": e["what"], "card": card, "low": pair[0], "high": pair[1], "value": value,
                         "inside": pair[0] <= value <= pair[1]})
    return rows


def checks(runs: dict, plan: dict) -> list[dict]:
    """The plan's list "To check first when the results arrive", as far as a program can check it."""
    out = []

    def add(name: str, ok: bool | None, detail: str) -> None:
        out.append({"check": name, "ok": ok, "detail": detail})

    have = {j: r["summary"] for j, r in runs.items() if r["summary"]}
    low, high = plan["stop"]["first_loss"]
    first = {j: s.get("first_loss") for j, s in have.items()}
    add("first loss", all(v is not None and low <= v <= high for v in first.values()) if first else None,
        ", ".join(f"{j} {v}" for j, v in first.items()) + f"; expected {low} to {high}")
    late = plan["stop"]["loss_at_step"]
    at = {j: next((e["loss"] for e in runs[j]["evals"] if e["step"] == late["step"]), None) for j in have}
    add(f"held-out loss at step {late['step']:,}", all(v is not None and v < late["above"] for v in at.values()) if at else None,
        ", ".join(f"{j} {v}" for j, v in at.items()) + f"; has to be under {late['above']}")
    add("every run ended by itself", all(s["status"] == "ok" for s in have.values()) if have else None,
        ", ".join(f"{j} {s['status']}" + (f" ({s.get('stopped') or s.get('error')})" if s["status"] != "ok" else "") for j, s in have.items()))
    need = train.budget(plan)["tokens"] + 1
    counts = {s["train_tokens"] for s in have.values()}
    add("the token file is long enough", all(n >= need for n in counts) if counts else None,
        f"{', '.join(f'{n:,}' for n in sorted(counts))} tokens; the run reads {need:,}")
    for key, name in (("tokens_file_sha256", "token file"), ("first_weights_sha256", "first weights"), ("order_sha256", "order of the text")):
        seen = {s.get(key) for s in have.values()}
        cells = {c.get("first_weights_sha256") for r in runs.values() for c in r["cells"] if c["status"] == "ok"} if key == "first_weights_sha256" else set()
        add(f"the same {name} in every job", len(seen | cells) == 1 and None not in seen if seen else None,
            f"{len(seen | cells)} checksum(s) in {len(have)} jobs" + (f" and {sum(len(r['cells']) for r in runs.values())} timed pieces" if cells else "")
            + (": " + next(iter(seen))[:12] if len(seen | cells) == 1 and None not in seen else ""))
    weights = {s.get("weights") for s in have.values()}
    add("number of weights", weights == {train.parameters(plan)["all"]} if weights else None,
        f"{', '.join(f'{w:,}' for w in weights if w)}; the plan counts {train.parameters(plan)['all']:,}")
    busy = {j: s.get("gpu_util_mean") for j, s in have.items() if s["status"] == "ok"}
    add("the card was busy during the main run (90 % or more)", all(v is not None and v >= 90 for v in busy.values()) if busy else None,
        ", ".join(f"{j} {v} %" for j, v in busy.items()))
    t = plan["train"]
    agree = {}
    for j in MAIN:
        if done(runs.get(j)) and (c := cell(runs[j], t["precision"], bool(t["compile"]), t["batch"])):
            agree[j] = round(c["tok_s"] / runs[j]["summary"]["tok_s_median_step"], 3)
    add("the timed piece with the main run's setting agrees with the main run (within 5 %)",
        all(0.95 <= v <= 1.05 for v in agree.values()) if agree else None,
        ", ".join(f"{j} {v} times the main run's usual step" for j, v in agree.items()))
    add("the samples are read by a person", None, "not something a program can check")
    return out


def levels(runs: dict, plan: dict) -> list[dict]:
    rows = []
    for level in plan["eval"]["levels"]:
        row: dict = {"level": level}
        for j, r in runs.items():
            if r["summary"]:
                row[j] = next((x for x in r["summary"]["levels"] if x["level"] == level), {"step": None})
        rows.append(row)
    return rows


def sample_agreement(runs: dict) -> list[dict]:
    """For every other job against the A40 run: how many tokens of each sample agree, from the start and in all."""
    rows = []
    base = runs.get("a40")
    if not base or not base["samples"]:
        return rows
    for j, r in runs.items():
        if j == "a40" or not r["samples"]:
            continue
        for a, b in zip(base["samples"], r["samples"]):
            lead = next((k for k, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), len(a["tokens"]))
            rows.append({"job": j, "opening": a["opening"], "way": a["way"], "tokens": len(a["tokens"]), "same_from_start": lead,
                         "same_in_place": sum(x == y for x, y in zip(a["tokens"], b["tokens"]))})
    return rows


def report(raw: Path, plan: dict) -> dict:
    runs = load(raw)
    values = measured(runs, plan)
    rows = against(plan, values)
    return {"jobs": list(runs), "checks": checks(runs, plan), "expected": rows,
            "inside": sum(r["inside"] for r in rows), "ranges": len(rows),
            "misses": [r for r in rows if not r["inside"]],
            "not_measured": [e["id"] for e in plan["expected"] if not values[e["id"]]],
            "levels": levels(runs, plan), "samples": sample_agreement(runs),
            "runs": {j: {k: r["summary"].get(k) for k in ("status", "precision", "steps", "tokens", "train_s", "stage_s", "job_s", "su", "tok_s",
                                                          "tok_s_median_step", "first_step_s", "compile_s", "step_s_median", "gpu_util_mean",
                                                          "power_mean_w", "vram_peak_mib", "torch_peak_allocated_mib", "first_loss", "final",
                                                          "eval_s", "partition")}
                     for j, r in runs.items() if r["summary"]},
            "cells": {j: r["cells"] for j, r in runs.items() if r["cells"]}}


def num(x) -> str:
    return "" if x is None else (f"{x:,}" if isinstance(x, int) else f"{x:g}")


def markdown(rep: dict) -> str:
    out = [f"Jobs in these records: {', '.join(rep['jobs']) or 'none'}.", "", "## Checked first", "",
           "| Check | | What the records say |", "|---|---|---|"]
    for c in rep["checks"]:
        out.append(f"| {c['check']} | {'' if c['ok'] is None else ('ok' if c['ok'] else '**no**')} | {c['detail']} |")
    out += ["", "## Against the expectations", "",
            f"{rep['inside']} of {rep['ranges']} ranges hold." + (f" Not measured yet: {', '.join(rep['not_measured'])}." if rep["not_measured"] else ""), "",
            "| | Card | Expected | Measured | |", "|---|---|---|---|---|"]
    for r in rep["expected"]:
        out.append(f"| {r['what']} | {r['card']} | {r['low']:g} to {r['high']:g} | {num(r['value'])} | {'inside' if r['inside'] else '**outside**'} |")
    out += ["", "## The runs", "",
            "| Job | Ended | Arithmetic | Steps | Minutes of training | Minutes of the job | Tokens/s over the run | Tokens/s, a usual step | "
            "First step, s | Card busy, % | Peak memory, MiB | Held-out loss at the end | The same with 32-bit arithmetic | Loss per character |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for j, s in rep["runs"].items():
        f = s.get("final") or {}
        out.append(f"| {j} | {s['status']} | {s['precision']} | {num(s['steps'])} | {s['train_s'] / 60:.1f} | {s['job_s'] / 60:.1f} | {num(s.get('tok_s'))} | "
                   f"{num(s.get('tok_s_median_step'))} | {num(s.get('first_step_s'))} | {num(s.get('gpu_util_mean'))} | {num(s.get('vram_peak_mib'))} | "
                   f"{num(f.get('loss'))} | {num(f.get('loss_32bit'))} | {num(f.get('loss_per_character'))} |")
    jobs = list(rep["runs"])
    out += ["", "## When each level of held-out loss was first reached", "",
            "Step of the evaluation, and the minutes of training up to it. An evaluation comes every "
            "few hundred steps, so the time cannot be read more finely than that.", "",
            "| Level | " + " | ".join(jobs) + " |", "|---|" + "---|" * len(jobs)]
    for row in rep["levels"]:
        shown = [f"step {row[j]['step']:,}, {row[j]['train_s'] / 60:.1f} min" if row.get(j, {}).get("step") else "not reached" for j in jobs]
        out.append(f"| {row['level']:g} | " + " | ".join(shown) + " |")
    if rep["samples"]:
        out += ["", "## Written samples against those of the A40 run", "",
                "| Job | Opening | Way | Tokens the same from the start | Tokens the same in place |", "|---|---|---|---|---|"]
        for r in rep["samples"]:
            out.append(f"| {r['job']} | {r['opening'] + 1} | {r['way']} | {r['same_from_start']} of {r['tokens']} | {r['same_in_place']} of {r['tokens']} |")
    if rep["cells"]:
        out += ["", "## The timed pieces", "",
                "| Job | Arithmetic | Compiled | Sequences a step | | ms a step | Tokens/s | Peak memory, MiB | Card busy, % | First step, s |", "|---|---|---|---|---|---|---|---|---|---|"]
        for j, cells in rep["cells"].items():
            for c in cells:
                ms = f"{c['step_s_median'] * 1000:.1f}" if "step_s_median" in c else ""
                out.append(f"| {j} | {c['precision']} | {'yes' if c['compiled'] else 'no'} | {c['batch']} | {c['status']} | {ms} | {num(c.get('tok_s'))} | "
                           f"{num(c.get('torch_peak_allocated_mib'))} | {num(c.get('gpu_util_mean'))} | {num(c.get('first_step_s'))} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=train.ROOT / "results" / "raw_train")
    ap.add_argument("--plan", type=Path, default=train.PLAN)
    ap.add_argument("--no-write", action="store_true", help="print the report and write nothing")
    args = ap.parse_args()
    rep = report(args.raw, train.load(args.plan))
    text = markdown(rep)
    if not args.no_write:
        (args.raw / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        (args.raw / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
