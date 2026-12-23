"""Compare sizes of one model family: which card holds which size, memory, speed, and right answers.

    python -m gpubench.size --fit                                         # arithmetic, no run needed
    python -m gpubench.size --run DIR                                     # print the report of one card
    python -m gpubench.size --run DIR --plan configs/plan_size_h200.yaml --write DIR
    python -m gpubench.size --smallest-difference                         # what 450 questions can show

DIR is what gpubench/runner.py wrote for one of configs/plan_size*.yaml: one directory per size.

Fit      Arithmetic from the published serving runs: the memory the server may use on a card, less the
         weights, less what the 7B model's server kept for itself on that card, is the room for
         conversations. A size fits if that room holds one conversation of the plan's longest length.
         This is a prediction; the report of a run gives what the server really stated.
Memory   What the server's own log states: the loaded weights and the room left for conversations.
         A token of a conversation takes more memory in a larger model, so the room is also given as
         the number of long conversations it holds at once.
Speed    Output tokens a second per cell, as a ratio to the 7B model of the same job. Next to it is how
         busy the card was: a small model can be held back by the processor cores in front of the card.
Answers  How many of the 450 questions are right, and for every step from one size to the next, question
         by question: right before and wrong after (lost), and the other way round (gained). The test
         and the interval are those of gpubench/compress.py. A reply that is not a letter counts as
         wrong and is counted separately: a small model may explain instead of answering.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path
from statistics import mean

import yaml

from gpubench import compress

ROOT = Path(__file__).resolve().parent.parent
BASE = "qwen2.5-7b"                # the model whose published runs the arithmetic starts from


# ---------- which card holds which size ----------

def cards(raw: Path = ROOT / "results" / "raw") -> dict[str, dict]:
    """What each card's server said when it started the 7B model in the published serving runs."""
    out = {}
    for d in sorted(p for p in raw.iterdir() if (p / f"{BASE}__vllm" / "server.log.gz").exists()):
        text = gzip.open(d / f"{BASE}__vllm" / "server.log.gz", "rt", errors="replace").read()
        budget = re.search(r"\(0\.9, ([\d.]+) GiB\)", text)
        tokens = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
        if budget and tokens:
            out[d.name] = {"budget_gib": float(budget.group(1)), "base_tokens": int(tokens.group(1).replace(",", ""))}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["budget_gib"]))


def fit(models: dict, max_model_len: int, long_tokens: int, raw: Path = ROOT / "results" / "raw") -> list[dict]:
    """For every model and card: the room for conversations that the arithmetic leaves, in tokens."""
    file_gib = lambda m: m["download_gb"] * 1e9 / 2**30          # noqa: E731
    rows = []
    for name, m in models.items():
        row = {"model": name, "params_b": m["params_b"], "bits": m["bits"], "weights_gb": m["download_gb"], "cards": {}}
        for card, c in cards(raw).items():
            # everything on this card that was neither the 7B model's weight files nor room for conversations
            kept = c["budget_gib"] - file_gib(models[BASE]) - c["base_tokens"] * models[BASE]["kv_bytes_per_token"] / 2**30
            tokens = max(0, int((c["budget_gib"] - file_gib(m) - kept) * 2**30 / m["kv_bytes_per_token"]))
            row["cards"][card] = {"tokens": tokens, "fits": tokens >= max_model_len, "long_at_once": tokens // long_tokens}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["params_b"], -r["bits"]))


def fit_markdown(rows: list[dict]) -> str:
    names = list(rows[0]["cards"])
    lines = ["| Model | Bits | Weights, GB | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
    for r in rows:
        cells = [f"{c['long_at_once']}" if c["fits"] else "no" for c in r["cards"].values()]
        lines.append(f"| {r['model']} | {r['bits']} | {r['weights_gb']:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------- the report of one run ----------

def cell_stats(run: Path, stage: dict) -> tuple[dict[str, float], int]:
    """How busy the card was in each cell (mean over the timed repeats), and how many requests failed."""
    d = run / f"{stage['model']}__{stage['engine']}"
    busy: dict[str, list[float]] = {}
    for r in compress.jsonl(d / "repeats.jsonl"):
        if r.get("gpu_util_mean") is not None:
            busy.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["gpu_util_mean"])
    return {k: round(mean(v), 1) for k, v in busy.items()}, sum(not r["ok"] for r in compress.jsonl(d / "requests.jsonl"))


def step(smaller: dict, larger: dict, alpha: float) -> dict:
    """One step up in size, question by question. `gained` are questions only the larger model has right."""
    p = compress.pair(smaller["passes"][0], larger["passes"][0], alpha)
    n = p["questions"]
    lo, hi = p["interval"]                                    # of the net loss
    return {"from": smaller["model"], "to": larger["model"], **{k: p[k] for k in ("questions", "correct_before", "correct_after", "lost", "gained", "letter_changed", "p", "seen", "errors", "tiers")},
            "net_gained": p["gained"] - p["lost"], "interval": [round(-hi, 4), round(-lo, 4)],
            # the questions that flip the other way set how small a gain can be found
            "would_show": compress.smallest_difference(max(p["lost"], 1) / n, n, alpha)}


def against(expected: dict, gpu: str, row: dict) -> list[dict]:
    """Every expectation written into the plan for this model and card next to what came out."""
    name, items = row["model"], []
    if name in expected.get("weights_gib", {}):
        items.append(("weights_gib", expected["weights_gib"][name], row["weights_gib"]))
    if name in expected.get("right", {}):
        items.append(("right answers", expected["right"][name], row["right"]))
    card = expected.get(gpu, {}).get(name, {})
    if "cache_tokens" in card:
        items.append(("cache_tokens", card["cache_tokens"], row["cache_tokens"]))
    items += [(f"speed {cell}", band, row["cells"].get(cell, {}).get("ratio")) for cell, band in card.get("speed_ratio", {}).items()]
    return [{"what": w, "low": lo, "high": hi, "measured": got, "as_expected": None if got is None else lo <= got <= hi} for w, (lo, hi), got in items]


def report(run: Path, plan: dict, models: dict) -> dict:
    cfg = plan["compare"]
    gpu = json.loads((run / "env.json").read_text())["gpu_label"]
    variants = [compress.read_variant(run, s) for s in plan["stages"]]
    by_name = {v["model"]: v for v in variants}
    base = by_name[cfg["baseline"]]
    out = {"gpu": gpu, "plan": plan["name"], "baseline": base["model"], "alpha": cfg["alpha"], "speed_margin": cfg["speed_margin"],
           "long_tokens": cfg["long_tokens"], "busy_below": cfg["busy_below"], "complete": all(v["status"] == "ok" for v in variants), "variants": [], "steps": []}
    for stage, v in zip(plan["stages"], variants):
        spec = models.get(v["model"], {})
        busy, failed = cell_stats(run, stage)
        row = {k: v[k] for k in ("model", "status", "revision", "startup_s", "weights_gib", "working_gib", "cache_tokens", "kernel", "graph")}
        row.update(params_b=spec.get("params_b"), bits=spec.get("bits"), failed_requests=failed)
        # a token of a conversation takes this model's own number of bytes, not the 7B model's
        row["cache_gib"] = None if v["cache_tokens"] is None else round(v["cache_tokens"] * spec["kv_bytes_per_token"] / 2**30, 2)
        row["long_at_once"] = None if v["cache_tokens"] is None else v["cache_tokens"] // cfg["long_tokens"]
        row["cells"] = {}
        for cell, speeds in v["speeds"].items():
            if cell in base["speeds"]:
                row["cells"][cell] = {**compress.speed_ratio(base["speeds"][cell], speeds, cfg["speed_margin"]), "gpu_util": busy.get(cell),
                                      "card_busy": None if busy.get(cell) is None else busy[cell] >= cfg["busy_below"]}
        shared = {i for i, _ in v["sizes"]} & {i for i, _ in base["sizes"]}
        row["prompts_compared"] = len(shared)
        row["prompts_cut_differently"] = len({i for i, n in v["sizes"] ^ base["sizes"] if i in shared})
        row["right"] = sum(r["correct"] for r in v["passes"][0]) if v["passes"] else None
        row["questions"] = len(v["passes"][0]) if v["passes"] else None
        # a reply that is not a letter counts as wrong: a model that explains instead of answering loses the question
        row["no_letter"] = sum(r["predicted"] is None and not r["error"] for r in v["passes"][0]) if v["passes"] else None
        if len(v["passes"]) > 1:
            row["changed_by_itself"] = compress.pair(v["passes"][0], v["passes"][1], cfg["alpha"])
        row["expected"] = against(cfg.get("expected", {}), gpu, row)
        out["variants"].append(row)
    out["variants"].sort(key=lambda r: (r["params_b"] or 0, -(r["bits"] or 0)))
    for small, large in cfg["steps"]:
        if by_name[small]["passes"] and by_name[large]["passes"]:
            out["steps"].append(step(by_name[small], by_name[large], cfg["alpha"]))
    return out


def markdown(rep: dict) -> str:
    val = lambda x, form="{}": "not stated" if x is None else form.format(x)  # noqa: E731
    how = {"loaded": "loaded from an earlier run", "compiled": "compiled in this run", None: "not stated"}
    lines = [f"Card: {rep['gpu']}. Plan: {rep['plan']}. Speeds are ratios to {rep['baseline']}, measured in the same run." + ("" if rep["complete"] else " **The run is not complete.**"), "",
             "| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        lines.append(f"| {v['model']} | {val(v['params_b'])} | {val(v['bits'])} | {v['status']} | {val(v['weights_gib'])} | {val(v['working_gib'])} | {how[v.get('graph')]} | "
                     f"{val(v['cache_tokens'], '{:,}')} | {val(v['cache_gib'])} | {val(v['long_at_once'])} |")
    lines.append("")
    for v in rep["variants"]:
        if v["long_at_once"] is not None and v["long_at_once"] < 16:
            lines.append(f"**{v['model']}: the room holds {v['long_at_once']} long conversations at once, not the 16 that the long/16 cell sends. The others wait their turn, "
                         f"so that cell measures a full card and not 16 at once.**")
    if len({v["graph"] for v in rep["variants"] if v.get("graph")}) > 1:
        lines.append("**The room for conversations is not compared like for like:** some servers compiled their graph in this run and others loaded it from an earlier one.")
    lines += ["", "| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |", "|---|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        for cell, s in v["cells"].items():
            own = v["model"] == rep["baseline"]
            lines.append(f"| {v['model']} | {cell} | {s['tok_s']:,.1f} | {s['low']:,.1f} to {s['high']:,.1f} | {'' if own else format(s['ratio'], '.2f')} | "
                         f"{'baseline' if own else s['verdict']} | {val(s['gpu_util'])} |")
    lines.append("")
    for v in rep["variants"]:
        idle = [cell for cell, s in v["cells"].items() if s["card_busy"] is False]
        if idle:
            lines.append(f"{v['model']}: in {', '.join(idle)} the card was busy less than {rep['busy_below']} % of the time. There the speed is held back by something in front of the card, "
                         f"and the ratio says less about the model's size.")
    lines += ["", "| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |", "|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        same = v.get("changed_by_itself")
        lines.append(f"| {v['model']} | {val(v['right'])} | {val(v['questions'])} | {val(v['no_letter'])} | {val(same and same['correct_after'])} | {val(same and same['letter_changed'])} |")
    lines.append("")
    for v in rep["variants"]:
        if v["no_letter"]:
            lines.append(f"**{v['model']}: {v['no_letter']} of {v['questions']} replies were not a letter and count as wrong. Its number of right answers also measures whether it answers "
                         f"in the form that was asked for: of the {v['questions'] - v['no_letter']} replies that were a letter, {v['right']} were right.**")
    lines += ["", "| From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Gain that would most likely show, points |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rep["steps"]:
        lo, hi = (100 * x for x in s["interval"])
        lines.append(f"| {s['from']} | {s['to']} | {s['correct_before']} | {s['correct_after']} | {s['lost']} | {s['gained']} | {100 * s['net_gained'] / s['questions']:.1f} | "
                     f"{lo:.1f} to {hi:.1f} | {s['p']:.3f} | {100 * s['would_show']:.1f} |")
    lines.append("")
    for s in rep["steps"]:
        if s["seen"]:
            lines.append(f"{s['from']} to {s['to']}: a {'gain' if s['net_gained'] > 0 else 'loss'} of right answers was seen.")
        else:
            lines.append(f"{s['from']} to {s['to']}: no difference in right answers was seen; a gain of up to {100 * s['interval'][1]:.1f} points is not excluded.")
    for v in rep["variants"]:
        if v["failed_requests"]:
            lines.append(f"**{v['model']}: {v['failed_requests']} requests failed.**")
        if v["prompts_cut_differently"]:
            lines.append(f"**{v['model']}: {v['prompts_cut_differently']} of {v['prompts_compared']} texts were cut into a different number of tokens than for the baseline.**")
        for e in v["expected"]:
            lines.append(f"{v['model']}: expected {e['what']} {e['low']} to {e['high']}, measured {val(e['measured'])}" + ("." if e["as_expected"] is not False else ": not as expected."))
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="directory written by gpubench.runner")
    ap.add_argument("--plan", type=Path, default=ROOT / "configs" / "plan_size.yaml")
    ap.add_argument("--models", type=Path, default=ROOT / "configs" / "models_size.yaml")
    ap.add_argument("--write", type=Path, default=None, help="directory for report.json and report.md")
    ap.add_argument("--fit", action="store_true", help="print which card holds which size, from the published serving runs")
    ap.add_argument("--smallest-difference", action="store_true", help="print the gain that 450 questions find in four runs of five")
    a = ap.parse_args()
    plan = yaml.safe_load(a.plan.read_text())
    listed = yaml.safe_load(a.models.read_text())
    if a.fit:
        print(fit_markdown(fit({**listed["models"], **listed.get("left_out", {})}, plan["max_model_len"], plan["compare"]["long_tokens"])), end="")
        return 0
    if a.smallest_difference:
        for other_way in (0.02, 0.04, 0.06):
            d = compress.smallest_difference(other_way, 450, plan["compare"]["alpha"])
            print(f"if {100 * other_way:g} % of the questions flip the other way: a net gain of {100 * d:.1f} points ({math.ceil(450 * d)} questions)")
        return 0
    if not a.run:
        ap.error("--run is needed")
    rep = report(a.run, plan, listed["models"])
    text = markdown(rep)
    if a.write:
        a.write.mkdir(parents=True, exist_ok=True)
        (a.write / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        (a.write / "report.md").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
