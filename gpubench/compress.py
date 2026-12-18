"""Compare the same model stored with 16, 8 and 4 bits: memory, speed, and right answers.

    python -m gpubench.compress --run results/raw_compress/a40                    # print the report
    python -m gpubench.compress --run DIR --write DIR                            # DIR/report.json and report.md
    python -m gpubench.compress --smallest-difference                            # what 450 questions can show

DIR is what gpubench/runner.py wrote for configs/plan_compress.yaml: one directory per variant.

Memory   The server fills the card whatever the model's size, so the card's total says nothing. What is
         compared is what the server's own log states: the memory of the loaded weights, and the room
         that was left for running conversations (the key/value cache).
Speed    Output tokens a second per cell, as a ratio to the 16-bit variant of the same job. A difference
         counts only if it is larger than the margin in the plan and the repeats do not overlap.
Answers  Question by question: how many were right with 16 bits and wrong now (lost), and the other way
         round (gained). Questions answered alike by both say nothing about the difference. The test is
         the exact sign test on lost against gained (McNemar); the interval is for the net loss in
         percentage points (Agresti and Min's). "No difference seen" is not "no difference": the report
         gives the interval, and the loss that the questions would most likely have shown.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist, mean

import yaml

ROOT = Path(__file__).resolve().parent.parent
KV_BYTES = 57344                  # per token, configs/models_compress.yaml; the same for every variant


# ---------- right answers ----------

def sign_test(lost: int, gained: int) -> float:
    """Exact two-sided p value for `lost` against `gained` if both were equally likely."""
    n = lost + gained
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2**n)


def net_interval(lost: int, gained: int, n: int, alpha: float) -> tuple[float, float]:
    """Interval for the net loss as a share of the questions (Agresti and Min 2005: half a question added to each cell)."""
    z = NormalDist().inv_cdf(1 - alpha / 2)
    b, c, m = lost + 0.5, gained + 0.5, n + 2
    d = (b - c) / m
    half = z * math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / m)) / m
    return d - half, d + half


@lru_cache(maxsize=None)
def _fewest_lost(changed: int, alpha: float) -> int | None:
    """The smallest number of lost among `changed` questions that the test calls a loss."""
    return next((l for l in range(changed // 2 + 1, changed + 1) if sign_test(l, changed - l) <= alpha), None)


def chance_to_see(net: float, gained: float, n: int, alpha: float) -> float:
    """Chance that the test finds a loss when really `gained` of the questions flip to right and `gained + net` to wrong."""
    flip = net + 2 * gained
    if flip <= 0:
        return 0.0
    share, total = (gained + net) / flip, 0.0
    for changed in range(1, n + 1):
        need = _fewest_lost(changed, alpha)
        p_changed = math.comb(n, changed) * flip**changed * (1 - flip) ** (n - changed)
        if need is None or p_changed < 1e-13:
            continue
        total += p_changed * sum(math.comb(changed, l) * share**l * (1 - share) ** (changed - l) for l in range(need, changed + 1))
    return total


def smallest_difference(gained: float, n: int, alpha: float, chance: float = 0.8) -> float:
    """The net loss (share of the questions) that the test finds with the given chance, to 0.1 points, rounded up."""
    step = 1
    while chance_to_see(step / 1000, gained, n, alpha) < chance:
        step += 1
    return step / 1000


def pair(base: list[dict], other: list[dict], alpha: float) -> dict:
    """Two passes over the same questions, matched by question."""
    a, b = {r["id"]: r for r in base}, {r["id"]: r for r in other}
    if set(a) != set(b) or len(a) != len(base) or len(b) != len(other):
        raise ValueError("the two passes do not hold the same questions, each once")
    lost = sorted(q for q in a if a[q]["correct"] and not b[q]["correct"])
    gained = sorted(q for q in a if b[q]["correct"] and not a[q]["correct"])
    n = len(a)
    lo, hi = net_interval(len(lost), len(gained), n, alpha)
    p = sign_test(len(lost), len(gained))
    tiers = {t: {"lost": sum(a[q]["tier"] == t for q in lost), "gained": sum(a[q]["tier"] == t for q in gained),
                 "questions": sum(r["tier"] == t for r in base)} for t in dict.fromkeys(r["tier"] for r in base)}
    return {"questions": n, "correct_before": sum(r["correct"] for r in base), "correct_after": sum(r["correct"] for r in other),
            "lost": len(lost), "gained": len(gained), "net_lost": len(lost) - len(gained), "letter_changed": sum(a[q]["predicted"] != b[q]["predicted"] for q in a),
            "p": round(p, 5), "interval": [round(lo, 4), round(hi, 4)], "seen": p <= alpha, "tiers": tiers,
            "lost_ids": lost, "gained_ids": gained, "errors": sum(bool(r["error"]) for r in base + other)}


# ---------- one variant ----------

def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def memory(text: str) -> dict:
    """What the server's log says about memory, and which routine multiplies the compressed weights."""
    def number(pattern: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1).replace(",", "")) if m else None

    tokens = number(r"GPU KV cache size: ([\d,]+) tokens")
    kernel = re.search(r"Using (\w+) for AutoGPTQLinearMethod", text)
    # a server that finds its compiled graph on disk skips compiling and sets less working memory aside
    graph = "loaded" if "Directly load AOT compilation" in text else "compiled" if "Compiling a graph" in text else None
    return {"graph": graph, "weights_gib": number(r"Model loading took ([\d.]+) GiB memory"), "working_gib": number(r"([\d.]+) GiB for peak activation"),
            "cache_tokens": None if tokens is None else int(tokens),
            "cache_gib": None if tokens is None else round(tokens * KV_BYTES / 2**30, 2), "kernel": kernel.group(1) if kernel else None}


def read_variant(run: Path, stage: dict) -> dict:
    d = run / f"{stage['model']}__{stage['engine']}"
    meta = json.loads((d / "stage.json").read_text()) if (d / "stage.json").exists() else {"status": "not run"}
    log = d / "server.log.gz"
    speeds: dict[str, list[float]] = {}
    for r in jsonl(d / "repeats.jsonl"):
        if r["n_ok"] == r["n_requests"]:                # a repeat with a failed request is not a speed
            speeds.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
    sizes = {(r["prompt_id"], r["prompt_tokens"]) for r in jsonl(d / "requests.jsonl") if r["ok"]}
    passes = [jsonl(p) for p in [d / "quality.jsonl", *sorted(d.glob("quality_pass*.jsonl"))] if p.exists()]
    sizes |= {(r["id"], r["prompt_tokens"]) for one in passes for r in one if not r["error"]}
    return {"model": stage["model"], "status": meta["status"], "revision": meta.get("revision"), "startup_s": meta.get("startup_s"),
            **memory(gzip.open(log, "rt", errors="replace").read() if log.exists() else ""),
            "speeds": speeds, "sizes": sizes, "passes": passes}


def speed_ratio(base: list[float], other: list[float], margin: float) -> dict:
    ratio = mean(other) / mean(base)
    apart = min(other) > max(base) or max(other) < min(base)
    verdict = "no clear difference" if abs(ratio - 1) <= margin or not apart else "faster" if ratio > 1 else "slower"
    return {"tok_s": round(mean(other), 1), "low": min(other), "high": max(other), "repeats": len(other), "ratio": round(ratio, 3), "verdict": verdict}


# ---------- the report ----------

def report(run: Path, plan: dict) -> dict:
    cfg = plan["compare"]
    variants = [read_variant(run, s) for s in plan["stages"]]
    base = next(v for v in variants if v["model"] == cfg["baseline"])
    out = {"gpu": json.loads((run / "env.json").read_text())["gpu_label"], "baseline": base["model"], "alpha": cfg["alpha"],
           "speed_margin": cfg["speed_margin"], "complete": all(v["status"] == "ok" for v in variants), "variants": []}
    for v in variants:
        row = {k: v[k] for k in ("model", "status", "revision", "startup_s", "weights_gib", "working_gib", "cache_tokens", "cache_gib", "kernel", "graph")}
        row["cells"] = {k: speed_ratio(base["speeds"][k], s, cfg["speed_margin"]) for k, s in v["speeds"].items() if k in base["speeds"]}
        # the variants' tokenizer files differ: if one cuts a text differently, the work was not the same
        shared = {i for i, _ in v["sizes"]} & {i for i, _ in base["sizes"]}
        row["prompts_compared"] = len(shared)
        row["prompts_cut_differently"] = len({i for i, n in v["sizes"] ^ base["sizes"] if i in shared})
        if len(v["passes"]) > 1:
            row["changed_by_itself"] = pair(v["passes"][0], v["passes"][1], cfg["alpha"])
        if v is not base and v["passes"] and base["passes"]:
            row["answers"] = pair(base["passes"][0], v["passes"][0], cfg["alpha"])
            row["answers"]["would_show"] = smallest_difference(max(row["answers"]["gained"], 1) / row["answers"]["questions"], row["answers"]["questions"], cfg["alpha"])
        if v["model"] in cfg.get("expected", {}):
            row["expected"] = against(cfg["expected"][v["model"]], row)
        out["variants"].append(row)
    return out


def against(expected: dict, row: dict) -> list[dict]:
    """Every expectation written into the plan next to what came out."""
    items = [("weights_gib", expected["weights_gib"], row["weights_gib"])]
    items += [(f"speed {cell}", band, row["cells"].get(cell, {}).get("ratio")) for cell, band in expected["speed_ratio"].items()]
    items.append(("net_lost", expected["net_lost"], row.get("answers", {}).get("net_lost")))
    return [{"what": w, "low": lo, "high": hi, "measured": got, "as_expected": None if got is None else lo <= got <= hi} for w, (lo, hi), got in items]


def markdown(rep: dict) -> str:
    val = lambda x, form="{}": "not stated" if x is None else form.format(x)  # noqa: E731
    lines = [f"Card: {rep['gpu']}. Baseline: {rep['baseline']}, measured in the same run." + ("" if rep["complete"] else " **The run is not complete.**"), "",
             "| Variant | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Routine |",
             "|---|---|---|---|---|---|---|---|"]
    how = {"loaded": "loaded from an earlier run", "compiled": "compiled in this run", None: "not stated"}
    base = next(v for v in rep["variants"] if v["model"] == rep["baseline"])
    for v in rep["variants"]:
        lines.append(f"| {v['model']} | {v['status']} | {val(v['weights_gib'])} | {val(v['working_gib'])} | {how[v.get('graph')]} | {val(v['cache_tokens'], '{:,}')} | "
                     f"{val(v['cache_gib'])} | {v['kernel'] or 'none named'} |")
    uneven = [v for v in rep["variants"] if v.get("graph") != base.get("graph") and None not in (v["working_gib"], base["working_gib"])]
    if uneven:
        lines += ["", f"**The room for conversations is not compared like for like.** The baseline's graph was {how[base.get('graph')]} and it set "
                  f"{base['working_gib']} GiB of working memory aside; for {', '.join(v['model'] for v in uneven)} the graph was {how[uneven[0].get('graph')]} and "
                  f"{uneven[0]['working_gib']} GiB were set aside. That difference comes from the start of the server, not from the bits per weight."]
    lines += ["", "| Variant | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | |", "|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        for cell, s in v["cells"].items():
            own = v["model"] == rep["baseline"]
            lines.append(f"| {v['model']} | {cell} | {s['tok_s']:,.1f} | {s['low']:,.1f} to {s['high']:,.1f} | {'' if own else format(s['ratio'], '.2f')} | {'baseline' if own else s['verdict']} |")
    lines += ["", "| Variant | Right before | Right after | Lost | Gained | Net loss, points | Interval, points | p | Loss that would most likely show, points |", "|---|---|---|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        a = v.get("answers")
        if a:
            lo, hi = (100 * x for x in a["interval"])
            lines.append(f"| {v['model']} | {a['correct_before']} | {a['correct_after']} | {a['lost']} | {a['gained']} | {100 * a['net_lost'] / a['questions']:.1f} | "
                         f"{lo:.1f} to {hi:.1f} | {a['p']:.3f} | {100 * a['would_show']:.1f} |")
    lines.append("")
    for v in rep["variants"]:
        a, same = v.get("answers"), v.get("changed_by_itself")
        if a and a["seen"]:
            lines.append(f"{v['model']}: a {'loss' if a['net_lost'] > 0 else 'gain'} of right answers was seen.")
        elif a:
            lines.append(f"{v['model']}: no difference in right answers was seen; a loss of up to {100 * a['interval'][1]:.1f} points is not excluded.")
        if same:
            lines.append(f"{v['model']}: asked twice, {same['letter_changed']} of {same['questions']} answers changed by themselves.")
        if v["prompts_cut_differently"]:
            lines.append(f"**{v['model']}: {v['prompts_cut_differently']} of {v['prompts_compared']} texts were cut into a different number of tokens than for the baseline.**")
        for e in v.get("expected", []):
            lines.append(f"{v['model']}: expected {e['what']} {e['low']} to {e['high']}, measured {val(e['measured'])}" + ("." if e["as_expected"] is not False else ": not as expected."))
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="directory written by gpubench.runner")
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "plan_compress.yaml")
    ap.add_argument("--write", type=Path, default=None, help="directory for report.json and report.md")
    ap.add_argument("--smallest-difference", action="store_true", help="print the loss that 450 questions find in four runs of five")
    a = ap.parse_args()
    plan = yaml.safe_load(a.plan.read_text())
    if a.smallest_difference:
        for gained in (0.0, 0.005, 0.01, 0.02, 0.04):
            d = smallest_difference(gained, 450, plan["compare"]["alpha"])
            print(f"if {100 * gained:g} % of the questions flip to right: a net loss of {100 * d:.1f} points ({math.ceil(450 * d)} questions)")
        return 0
    if not a.run:
        ap.error("--run is needed")
    rep = report(a.run, plan)
    text = markdown(rep)
    if a.write:
        a.write.mkdir(parents=True, exist_ok=True)
        (a.write / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        (a.write / "report.md").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
