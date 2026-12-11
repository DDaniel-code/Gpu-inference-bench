"""Build the data of docs/tune.html from the fine-tuning records.

    python scripts/build_tune.py            # write docs/data/tune-data.js
    python scripts/build_tune.py --check    # fail if the file is not what the records give

Everything comes from results/raw_finetune/<card>/ (env.json, stage.json and cells.jsonl, written by
`python -m gpubench.finetune`). Numbers that the page prints are formatted here, once. Memory is in
GB of 10^9 bytes, as on the other pages and in the cards' names; the records hold MiB.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench.gpus import GPUS  # noqa: E402

RAW = ROOT / "results" / "raw_finetune"
OUT = ROOT / "docs" / "data" / "tune-data.js"
MODEL = "qwen2.5-7b"
CARDS = ("a40", "a100", "h200")
# key in the records: name on the page, what it is in plain words
METHODS = {
    "lora": ("LoRA", "The model's own numbers are left as they are. Small extra tables are added next to them, and only those are trained."),
    "qlora": ("QLoRA", "The same small extra tables, and the model's own numbers are stored with 4 bits each instead of 16, to save memory."),
    "full": ("Full fine-tuning", "Every number of the model is trained. Besides the model the card must hold a correction for every "
                                 "number and two running averages of it."),
}
SPEED_SEQ = 512      # the speed chart shows the cells with this many tokens per text, so that only the number of texts changes


def gb(mib: float) -> float:
    return mib * 2**20 / 1e9


def gb_text(x: float) -> str:
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def read(card: str) -> dict:
    d = RAW / card
    env = json.loads((d / "env.json").read_text())
    stages, cells = {}, []
    for method in METHODS:
        s = d / f"{MODEL}__{method}"
        stages[method] = json.loads((s / "stage.json").read_text())
        cells += [json.loads(line) for line in (s / "cells.jsonl").read_text().splitlines() if line.strip()]
    return {"env": env, "stages": stages, "cells": cells, "complete": (d / "COMPLETE").exists()}


def build() -> dict:
    runs = {card: read(card) for card in CARDS}
    cells = {(card, c["method"], c["batch"], c["seq_len"]): c for card, r in runs.items() for c in r["cells"]}
    shapes = sorted({(k[2], k[3]) for k in cells}, key=lambda s: (s[0] * s[1], s[1]))
    sizes = sorted({b * n for b, n in shapes})

    cards = []
    for card in CARDS:
        env = runs[card]["env"]
        cards.append({"id": card, "short": GPUS[card]["short"], "vram_gb": GPUS[card]["vram_gb"],
                      "memory_gb": round(gb(env["gpu"]["memory_total_mib"]), 2), "memory_text": gb_text(gb(env["gpu"]["memory_total_mib"])),
                      "day": env["started_utc"][:10], "code": env["harness_version"][:7],
                      "left_before_mib": [runs[card]["stages"][m]["allocated_before_mib"] for m in METHODS]})
    short = {c["id"]: c["short"] for c in cards}

    methods = []
    for key, (name, what) in METHODS.items():
        st = runs[CARDS[0]]["stages"][key]
        loaded = max(gb(runs[c]["stages"][key]["loaded_allocated_mib"]) for c in CARDS)
        # the share is of the model's own numbers; the 4-bit stage counts its packed weights differently
        trained, total = st["params_trainable"], runs[CARDS[0]]["stages"]["full"]["params_total"]
        need = []
        for size in sizes:
            mine = [(card, b, n) for card in CARDS for b, n in shapes if b * n == size]
            ok = [cells[(card, key, b, n)] for card, b, n in mine if cells[(card, key, b, n)]["status"] == "ok"]
            fits = [card for card in CARDS if all(cells[(card, key, b, n)]["status"] == "ok" for b, n in shapes if b * n == size)]
            peaks = [gb(c["torch_peak_allocated_mib"]) for c in ok]
            need.append({"tokens": size, "tokens_text": f"{size:,}",
                         "shapes": [f"{b} × {n:,}" for b, n in shapes if b * n == size],
                         "peak_gb": round(max(peaks), 2) if peaks else None, "peak_text": gb_text(max(peaks)) if peaks else None,
                         "peak_spread_gb": round(max(peaks) - min(peaks), 2) if peaks else None,
                         "fits": fits, "fits_text": fits_text([short[c] for c in fits], len(CARDS))})
        speed = []
        for card in CARDS:
            for b, n in shapes:
                c = cells[(card, key, b, n)]
                ran = c["status"] == "ok"
                speed.append({"card": card, "batch": b, "seq_len": n, "tokens": b * n, "shape": f"{b} × {n:,}", "ok": ran,
                              "tok_s": round(c["train_tok_s"], 1) if ran else None, "tok_s_text": f"{c['train_tok_s']:,.0f}" if ran else None,
                              "step_text": f"{c['step_s_median']:.2f}" if ran else None,
                              "peak_text": gb_text(gb(c["torch_peak_allocated_mib"])) if ran else None,
                              "busy_text": f"{c['gpu_util_mean']:.0f}" if ran and c.get("gpu_util_mean") is not None else None})
        methods.append({"key": key, "name": name, "what": what, "trained": trained, "total": total,
                        "trained_text": f"{trained / 1e6:.0f} million" if trained < 1e9 else f"{trained / 1e9:.1f} billion",
                        "share_text": f"{100 * trained / total:.2f}" if trained < total else "100",
                        "all": trained == total, "loaded_text": gb_text(loaded), "need": need, "speed": speed})
    by_key = {m["key"]: m for m in methods}

    # what the page says in words, computed here
    def tok_s(method: str, card: str, size: int) -> float | None:
        c = cells.get((card, method, size // SPEED_SEQ, SPEED_SEQ))
        return c["train_tok_s"] if c and c["status"] == "ok" else None

    speed_sizes = [s for s in sizes if any(tok_s(m, c, s) for m in METHODS for c in CARDS)]
    shown = max(s for s in speed_sizes if all(tok_s("lora", c, s) for c in CARDS))       # the largest step that LoRA ran on every card
    rates = {c: tok_s("lora", c, shown) for c in CARDS}
    fast, slow = max(rates, key=rates.get), min(rates, key=rates.get)
    ratios = [cells[(card, "qlora", b, n)]["train_tok_s"] / cells[(card, "lora", b, n)]["train_tok_s"]
              for card in CARDS for b, n in shapes
              if cells[(card, "qlora", b, n)]["status"] == "ok" and cells[(card, "lora", b, n)]["status"] == "ok"]
    full_need = [n for n in by_key["full"]["need"] if n["peak_gb"] is not None]
    light_all = [s for s in sizes if all(len(by_key[m]["need"][sizes.index(s)]["fits"]) == len(CARDS) for m in ("lora", "qlora"))]
    nowhere = [s for s in sizes if all(not by_key[m]["need"][sizes.index(s)]["fits"] for m in METHODS)]

    full_cells = [cells[(c, "full", b, n)] for c in CARDS for b, n in shapes if cells[(c, "full", b, n)]["status"] == "ok"]
    first_full = full_cells[0]
    first_lora = cells[(first_full["gpu"], "lora", first_full["batch"], first_full["seq_len"])]
    top = max(max(c["memory_gb"] for c in cards), max(n["peak_gb"] or 0 for m in methods for n in m["need"]))
    step = 40 if top <= 200 else 100
    axis = step * math.ceil(top / step)
    best = max(c["train_tok_s"] for c in cells.values() if c["status"] == "ok")
    speed_axis = 5000 * math.ceil(best / 5000 + 0.01)

    return {
        "model": {"id": MODEL, "repo": runs[CARDS[0]]["stages"]["lora"]["repo"], "total_text": f"{by_key['full']['total'] / 1e9:.1f}"},
        "plan": {"warmup": first_lora["warmup_steps"], "timed": first_lora["timed_steps"], "seq": SPEED_SEQ, "seq_text": f"{SPEED_SEQ:,}"},
        "cards": cards, "methods": methods,
        "sizes": [{"tokens": s, "tokens_text": f"{s:,}", "texts": s // SPEED_SEQ} for s in sizes],
        "speed_sizes": speed_sizes, "speed_default": shown,
        "memory_axis": {"max": axis, "ticks": list(range(0, axis + 1, step))},
        "speed_axis": {"max": speed_axis, "ticks": list(range(0, speed_axis + 1, 5000)), "tick_texts": [f"{t:,}" for t in range(0, speed_axis + 1, 5000)]},
        "say": {
            "full_min_text": gb_text(min(n["peak_gb"] for n in full_need)),
            "full_cards": [short[c] for c in CARDS if any(c in n["fits"] for n in full_need)],
            "light_all_text": f"{max(light_all):,}", "nowhere_text": " and ".join(f"{s:,}" for s in nowhere),
            "speed_tokens_text": f"{shown:,}", "fast": short[fast], "slow": short[slow],
            "fast_over_slow_text": f"{rates[fast] / rates[slow]:.1f}",
            "qlora_low_text": f"{100 * min(ratios):.0f}", "qlora_high_text": f"{100 * max(ratios):.0f}",
            "full_first_loss_text": f"{first_full['loss_first']:.2f}", "lora_first_loss_text": f"{first_lora['loss_first']:.2f}",
            "full_cells": len(full_cells), "full_ended_higher": sum(c["loss_last"] > c["loss_first"] for c in full_cells),
            "combinations": len(cells), "ran": sum(c["status"] == "ok" for c in cells.values()),
        },
        "sources": {"records": "results/raw_finetune/", "plan": "configs/plan_finetune.yaml", "code": "gpubench/finetune.py"},
    }


def fits_text(names: list[str], of: int) -> str:
    if not names:
        return "did not fit on any card"
    if len(names) == of:
        return "fits on all " + {2: "two", 3: "three"}.get(of, str(of))
    return "only on the " + " and the ".join(names)


def text(data: dict) -> str:
    return ("/* Generated by scripts/build_tune.py from results/raw_finetune/. Do not edit. */\n"
            "window.TUNE_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = text(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print("docs/data/tune-data.js is out of date: run scripts/build_tune.py")
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted) / 1000:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
