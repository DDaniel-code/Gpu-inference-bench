"""Generate the data and the README animation of the site in docs/ from the summary tables.

    python scripts/build_site.py            # write docs/data/site-data.js and docs/assets/token-race.svg
    python scripts/build_site.py --check    # fail if either file is not what the tables give

The site shows no number that is not in results/summary/ (or, for the sample answer, in
results/raw/). Run this after `python -m gpubench.summarize` whenever results change.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

from gpubench.gpus import GPUS  # noqa: E402
from readme_tables import num as table_num, usd as table_usd  # noqa: E402  (one way of rounding for README and page)
import build_train  # noqa: E402  (the training page's data: the map's first step quotes its figures)
import build_tune  # noqa: E402  (the fine-tuning page's data: the map's second step quotes its counts)

SUMMARY = ROOT / "results" / "summary"
DATA_JS = ROOT / "docs" / "data" / "site-data.js"
RACE_SVG = ROOT / "docs" / "assets" / "token-race.svg"

MODEL = "qwen2.5-7b"   # the primary model: the only one measured with both engines
ENGINE = "vllm"
RACE_PROMPT = "short"
RACE_CONCURRENCY = (1, 64)


def num(x, digits: int = 5):
    """A float rounded to `digits` significant digits, or None for a missing value."""
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    x = float(x)
    if x == 0:
        return 0
    r = round(x, digits - 1 - math.floor(math.log10(abs(x))))
    return int(r) if r == int(r) and abs(r) >= 1000 else r


def size_facts() -> tuple[list[str], list[dict]]:
    """The map's lines about model size, from the reports in results/raw_size/ (gpubench/size.py)."""
    raw = ROOT / "results" / "raw_size"
    listed = yaml.safe_load((ROOT / "configs" / "models_size.yaml").read_text())["models"]
    label = lambda m: m.split("-")[1].upper()                                       # noqa: E731  qwen2.5-7b-gptq-int4 -> 7B
    reports = {p.parent: json.loads(p.read_text()) for p in sorted(raw.glob("*/*/report.json")) if (p.parent / "COMPLETE").exists()}
    # which sizes ran on which cards: one entry per plan, because not every size ran on every card
    ran: dict[tuple[int, tuple[str, ...]], list[str]] = {}
    for r in reports.values():
        ms = tuple(v["model"] for v in r["variants"] if v["status"] == "ok")
        ran.setdefault((r["variants"][0]["bits"], ms), []).append(r["gpu"])
    both = lambda xs: (", ".join(xs[:-1]) + " and " + xs[-1]) if len(xs) > 1 else xs[0]   # noqa: E731
    facts = ["Sizes in billion parameters (B): " + "; ".join(
        f"{both([label(m) for m in ms])} with {bits}-bit weights on {both(['the ' + c.upper() for c in sorted(cards, key=lambda c: (len(c), c))])}"
        for (bits, ms), cards in sorted(ran.items(), key=lambda kv: (-kv[0][0], len(kv[1]) == 1)))]
    # a step up in size that the questions showed on every card, and one they did not
    steps: dict[tuple[str, str, int], list[bool]] = {}
    for r in reports.values():
        for s in r["steps"]:
            steps.setdefault((s["from"], s["to"], listed[s["to"]]["bits"]), []).append(s["seen"] and s["net_gained"] > 0)
    seen = [f"{label(a)} to {label(b)} ({bits} bit)" for (a, b, bits), flags in steps.items() if all(flags)]
    unseen = [f"{label(a)} to {label(b)} ({bits} bit)" for (a, b, bits), flags in steps.items() if not any(flags)]
    assert len(seen) + len(unseen) == len(steps), "the cards disagree about a step: say so on the map"
    questions = next(iter(reports.values()))["steps"][0]["questions"]
    facts.append(f"{questions} questions: more right answers from " + ", ".join(seen) + ("; no difference seen from " + ", ".join(unseen) if unseen else ""))
    missing = sorted(label(m) + f" with {spec['bits']}-bit weights" for m, spec in listed.items()
                     if not any((d / f"{m}__vllm" / "DONE").exists() for d in reports))
    if missing:
        facts.append("Not measured: " + ", ".join(missing))
    return facts, [{"text": "See what a larger model costs and gains", "href": "size.html"},
                   {"text": "the records", "href": "https://github.com/DDaniel-code/Gpu-inference-bench/blob/main/results/raw_size/README.md"}]


def compress_facts() -> tuple[list[str], list[dict]]:
    """The map's lines about compression, from the reports in results/raw_compress/ (gpubench/compress.py)."""
    raw = ROOT / "results" / "raw_compress"
    reports = [json.loads(p.read_text()) for p in sorted(raw.glob("*/report.json")) if (p.parent / "COMPLETE").exists()]
    bits = {k: m["bits"] for k, m in yaml.safe_load((ROOT / "configs" / "models_compress.yaml").read_text())["models"].items()}
    first = sorted(reports[0]["variants"], key=lambda v: -bits[v["model"]])
    # GB of 10^9 bytes, as everywhere on the site; the reports state GiB
    weights = ", ".join(f"{v['weights_gib'] * 2**30 / 1e9:.1f} GB at {bits[v['model']]} bit" for v in first)
    answers = [v["answers"] for r in reports for v in r["variants"] if "answers" in v]
    questions = answers[0]["questions"]
    seen = "a loss of right answers was seen" if any(a["seen"] and a["net_lost"] > 0 for a in answers) else "no loss of right answers was seen"
    facts = [f"{len(reports)} GPUs, the same model with {', '.join(str(bits[v['model']]) for v in first[:-1])} and {bits[first[-1]['model']]} bits per weight",
             f"Weights in memory: {weights}", f"{questions} questions: {seen}"]
    return facts, [{"text": "See what it saves", "href": "compress.html"},
                   {"text": "the records", "href": "https://github.com/DDaniel-code/Gpu-inference-bench/blob/main/results/raw_compress/README.md"}]


def build() -> dict:
    cells = pd.read_csv(SUMMARY / "cells.csv")
    env = pd.read_csv(SUMMARY / "env.csv").set_index("gpu")
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    pricing = yaml.safe_load((ROOT / "configs" / "pricing.yaml").read_text())
    price = {v["gpu_label"]: v["usd_per_hour"] for v in pricing["instances"].values()}
    roadmap = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())

    stages_csv = pd.read_csv(SUMMARY / "stages.csv")
    stage = stages_csv[(stages_csv.model == MODEL) & (stages_csv.engine == ENGINE)].set_index("gpu")
    gpus = []
    for label, g in GPUS.items():
        e = env.loc[label]
        gpus.append({
            "id": label,
            "short": g["short"],
            "vram_gb": g["vram_gb"],
            "site": g["site"],
            "instance_type": None if pd.isna(e["instance_type"]) else e["instance_type"],
            "usd_per_hour": price.get(label),
            # Memory in GB (10^9 bytes), as in the cards' names. The driver reports MiB, vLLM GiB.
            "memory_gb": num(e["gpu_memory_mib"] * 2**20 / 1e9, 4),
            "cache_gb": num(stage.loc[label, "kv_cache_gib"] * 2**30 / 1e9, 4),
            "cache_tokens": int(stage.loc[label, "kv_cache_tokens"]),
            "measured_from": e["started_utc"][:10],
            "measured_to": e["finished_utc"][:10],
            "source": f"results/raw/{label}/",
        })

    sel = cells[(cells.model == MODEL) & (cells.engine == ENGINE)]
    rows = []
    for r in sel.itertuples():
        rows.append({
            "gpu": r.gpu,
            "prompt": r.prompt,
            "concurrency": int(r.concurrency),
            "status": r.status,
            "prompt_tokens": num(r.prompt_tokens_mean, 4),
            "output_tokens": num(r.output_tokens_mean, 4),
            "tok_s": num(r.agg_tok_s_mean),
            # as printed: formatted by the function that writes the README tables, from the same value
            "tok_s_text": table_num(r.agg_tok_s_mean),
            "per_request_tok_s_text": table_num(r.req_tok_s_p50),
            "usd_per_m_tokens_text": None if pd.isna(r.usd_per_m_output_tokens) else table_usd(r.usd_per_m_output_tokens),
            "tok_s_min": num(r.agg_tok_s_min),
            "tok_s_max": num(r.agg_tok_s_max),
            "per_request_tok_s": num(r.req_tok_s_p50),
            "ttft_p50_s": num(r.ttft_p50_s, 4),
            "ttft_p95_s": num(r.ttft_p95_s, 4),
            "repeats": int(r.n_repeats) if not pd.isna(r.n_repeats) else None,
            "usd_per_m_tokens": num(r.usd_per_m_output_tokens),
        })
    order = {g: i for i, g in enumerate(GPUS)}
    prompts = ["short", "medium", "long"]
    rows.sort(key=lambda r: (order[r["gpu"]], prompts.index(r["prompt"]), r["concurrency"]))

    # One real answer from the benchmark, typed out by the page at the measured speed.
    sample = None
    with open(ROOT / "results" / "raw" / "l4" / f"{MODEL}__{ENGINE}" / "samples.jsonl") as f:
        for line in f:
            s = json.loads(line)
            if s["prompt"] == RACE_PROMPT and s["concurrency"] == 1 and s["ok"]:
                sample = {"text": s["text"], "tokens": s["completion_tokens"],
                          "chars": len(s["text"]), "words": len(s["text"].split()),
                          "source": f"results/raw/l4/{MODEL}__{ENGINE}/samples.jsonl"}
                break
    assert sample, "no sample answer found"

    # Words per token over every stored short-prompt answer of the primary model.
    words = tokens = 0
    for label in GPUS:
        with open(ROOT / "results" / "raw" / label / f"{MODEL}__{ENGINE}" / "samples.jsonl") as f:
            for line in f:
                s = json.loads(line)
                if s["prompt"] == RACE_PROMPT and s["ok"]:
                    words += len(s["text"].split())
                    tokens += s["completion_tokens"]

    ok = cells[cells.status == "ok"]
    stages = []
    for st in roadmap["stages"]:
        st = dict(st)
        if st["id"] == "serve":
            st["counts"] = {"gpus": int(cells.gpu.nunique()), "models": int(cells.model.nunique()),
                            "engines": int(cells.engine.nunique()), "cells": int(len(cells)),
                            "cells_ok": int(len(ok))}
        if st["id"] == "train" and st["status"] == "measured":
            say = build_train.build()["say"]
            st["facts"] = [f"The same run on the {say['cards']}: {say['minutes']} minutes of training",
                           f"Held-out loss at the end: {say['loss_cards']} on every card; {say['inside']} of {say['ranges']} expectations held"]
            st["links"] = [{"text": "See the training", "href": "train.html"},
                           {"text": "the records", "href": "https://github.com/DDaniel-code/Gpu-inference-bench/blob/main/results/raw_train/README.md"}]
        if st["id"] == "finetune" and st["status"] == "measured":
            tune = build_tune.build()
            st["facts"] = [f"{len(tune['cards'])} GPUs, {len(tune['methods'])} ways of training",
                           f"{tune['say']['combinations']} combinations tried, {tune['say']['ran']} ran, the others did not fit"]
            st["links"] = [{"text": "See what fits", "href": "tune.html"},
                           {"text": "the records", "href": "https://github.com/DDaniel-code/Gpu-inference-bench/blob/main/results/raw_finetune/README.md"}]
        if st["id"] == "compress" and st["status"] == "measured":
            st["facts"], st["links"] = compress_facts()
        stages.append(st)

    also = []
    for item in roadmap.get("also_measured", []):
        item = dict(item)
        if item["id"] == "size":
            item["facts"], item["links"] = size_facts()
        also.append(item)

    return {
        "model": {"id": MODEL, "repo": models[MODEL]["repo"], "params_b": models[MODEL]["params_b"],
                  # 16-bit weights (bfloat16, configs/plan_full.yaml): two bytes per parameter
                  "weights_gb": num(models[MODEL]["params_b"] * 2, 4)},
        "engine": ENGINE,
        "pricing": {"region": pricing["region"], "checked": pricing["checked"]},
        "gpus": gpus,
        "cells": rows,
        "race": {"prompt": RACE_PROMPT, "concurrency": list(RACE_CONCURRENCY)},
        "sample": sample,
        "words_per_token": num(words / tokens, 3),
        "roadmap": {"stages": stages, "also_measured": also, "also_planned": roadmap["also_planned"]},
        "sources": {"cells": "results/summary/cells.csv", "env": "results/summary/env.csv",
                    "stages": "results/summary/stages.csv", "pricing": "configs/pricing.yaml",
                    "roadmap": "configs/roadmap.yaml", "models": "configs/models.yaml"},
    }


def data_js(data: dict) -> str:
    return ("// Generated by scripts/build_site.py from results/summary/. Do not edit by hand.\n"
            "window.SITE_DATA = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n")


def race_svg(data: dict) -> str:
    """An animated SVG for the README: both race modes, one after the other, in a loop.

    Pure CSS animation, so it plays inside an <img> on GitHub. All bars of one phase grow for the
    same time, so the length of a bar at any moment is proportional to the measured speed.
    """
    cell = {(c["gpu"], c["concurrency"]): c for c in data["cells"] if c["prompt"] == data["race"]["prompt"]}
    lanes = sorted(data["gpus"], key=lambda g: cell[(g["id"], 1)]["tok_s"])
    W, row_h, top, left, right = 880, 34, 112, 148, 150
    track = W - left - right
    H = top + row_h * len(lanes) + 46
    phases = []
    for i, c in enumerate(data["race"]["concurrency"]):
        best = max(cell[(g["id"], c)]["tok_s"] for g in lanes)
        phases.append({"key": "ab"[i], "c": c, "best": best,
                       "title": "One user at a time" if c == 1 else f"{c} users at the same time"})
    ratio = [cell[(g["id"], 64)]["tok_s"] / cell[(g["id"], 1)]["tok_s"] for g in lanes]
    spread = phases[0]["best"] / min(cell[(g["id"], 1)]["tok_s"] for g in lanes)
    notes = {
        "a": f"The fastest card writes {spread:.1f} times as fast as the slowest.",
        "b": f"The same cards write {min(ratio):.0f} to {max(ratio):.0f} times as much. The rent does not change, so each token costs that much less.",
    }
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" role="img" '
           f'aria-labelledby="t d" font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, sans-serif">',
           '<title id="t">Token race: one model on six GPUs</title>',
           '<desc id="d">Output tokens per second of Qwen2.5-7B on vLLM with short prompts. '
           + " ".join(f"{p['title']}: " + ", ".join(f"{g['short']} {cell[(g['id'], p['c'])]['tok_s_text']}" for g in lanes) + "."
                      for p in phases) + "</desc>",
           "<style>",
           ".bg{fill:#fcfcfb;stroke:#e1e0d9}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.mut{fill:#898781}",
           ".track{fill:#f0efec}.bar{fill:#2a78d6}",
           "@media (prefers-color-scheme:dark){.bg{fill:#1a1a19;stroke:#2c2c2a}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}"
           ".mut{fill:#898781}.track{fill:#2c2c2a}.bar{fill:#3987e5}}",
           ".a,.b{animation:12s linear infinite}.a{animation-name:showa}.b{animation-name:showb;opacity:0}",
           ".a .bar,.b .bar{transform-box:fill-box;transform-origin:left center;animation:12s linear infinite}",
           ".a .bar{animation-name:growa}.b .bar{animation-name:growb}",
           "@keyframes showa{0%,46%{opacity:1}50%,96%{opacity:0}100%{opacity:1}}",
           "@keyframes showb{0%,46%{opacity:0}50%,96%{opacity:1}100%{opacity:0}}",
           "@keyframes growa{0%{transform:scaleX(0)}25%,100%{transform:scaleX(1)}}",
           "@keyframes growb{0%,50%{transform:scaleX(0)}75%,100%{transform:scaleX(1)}}",
           "@media (prefers-reduced-motion:reduce){.a,.b,.a .bar,.b .bar{animation:none}.a{opacity:0}.b{opacity:1}}",
           "</style>",
           f'<rect class="bg" x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="12"/>',
           f'<text class="ink" x="24" y="38" font-size="20" font-weight="600">One model, six GPUs: how fast does the text come out?</text>']
    for p in phases:
        out.append(f'<g class="{p["key"]}">')
        out.append(f'<text class="ink" x="24" y="68" font-size="15" font-weight="600">{p["title"]}</text>')
        out.append(f'<text class="ink2" x="24" y="90" font-size="14">{notes[p["key"]]}</text>')
        for i, g in enumerate(lanes):
            y = top + i * row_h
            v = cell[(g["id"], p["c"])]["tok_s"]
            w = max(2.0, track * v / p["best"])
            out.append(f'<rect class="bar" x="{left}" y="{y + 5}" width="{w:.1f}" height="14" rx="3"/>')
            out.append(f'<text class="ink" x="{left + track + 12}" y="{y + 17}" font-size="14" font-weight="600">{cell[(g["id"], p["c"])]["tok_s_text"]}'
                       f'<tspan class="ink2" font-weight="400"> tokens/s</tspan></text>')
        out.append("</g>")
    for i, g in enumerate(lanes):
        y = top + i * row_h
        out.append(f'<text class="ink" x="24" y="{y + 17}" font-size="14" font-weight="600">{g["short"]}'
                   f'<tspan class="ink2" font-weight="400"> {g["vram_gb"]} GB</tspan></text>')
    out.append(f'<text class="ink2" x="24" y="{H - 18}" font-size="12">Measured: {data["model"]["repo"].split("/")[1]} on vLLM, '
               f'short prompts. A token is about three quarters of a word. '
               f'Data: results/summary/cells.csv</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files on disk instead of writing them")
    args = ap.parse_args()
    data = build()
    wanted = {DATA_JS: data_js(data), RACE_SVG: race_svg(data)}
    stale = []
    for path, text in wanted.items():
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(path.relative_to(ROOT))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print("out of date, run scripts/build_site.py:", ", ".join(map(str, stale)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
