"""Build docs/tune.html from the fine-tuning records.

    python scripts/build_tune.py            # write docs/tune.html
    python scripts/build_tune.py --check    # fail if the page is not what the records give

Everything comes from results/raw_finetune/<card>/ (env.json, stage.json and cells.jsonl, written by
`python -m gpubench.finetune`). Numbers that the page prints are formatted here, once. Memory is in
GB of 10^9 bytes, as on the other pages; the records hold MiB. The page's words are in
scripts/tune_page.html; the page has no script.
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
from plain_page import WORDS, bar_rows, fill, legend, listed, switch, table, title, write_or_check  # noqa: E402

RAW = ROOT / "results" / "raw_finetune"
OUT = ROOT / "docs" / "tune.html"
TEMPLATE = ROOT / "scripts" / "tune_page.html"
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
                      "memory_gb": round(gb(env["gpu"]["memory_total_mib"]), 2), "memory_text": f"{gb(env['gpu']['memory_total_mib']):.1f}",      # a card's total has one decimal on every page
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


def picked(d: dict) -> dict:
    """For the page: the numbers of its sentences, picked out of the data, and the data by key."""
    s, plan = d["say"], d["plan"]
    way = {m["key"]: m for m in d["methods"]}
    lora, qlora, full = way["lora"], way["qlora"], way["full"]
    need = {(m["key"], n["tokens"]): n for m in d["methods"] for n in m["need"]}
    speed = {(m["key"], x["card"], x["batch"], x["seq_len"]): x for m in d["methods"] for x in m["speed"]}
    shown = d["speed_default"]
    at = lambda key, card: speed[(key, card, shown // plan["seq"], plan["seq"])]       # noqa: E731
    small, mid, big = d["speed_sizes"]
    assert not lora["all"] and not qlora["all"] and full["all"] and (lora["trained_text"], lora["share_text"]) == (qlora["trained_text"], qlora["share_text"])
    assert len(s["full_cards"]) == 1 and need[("qlora", small)]["peak_gb"] < need[("lora", small)]["peak_gb"] and need[("qlora", mid)]["peak_gb"] < need[("lora", mid)]["peak_gb"]
    assert need[("qlora", big)]["peak_gb"] > need[("lora", big)]["peak_gb"]
    by_memory = sorted(d["cards"], key=lambda c: c["memory_gb"])
    the_full = next(c for c in d["cards"] if c["short"] == s["full_cards"][0])
    fast, slow = (next(c for c in d["cards"] if c["short"] == s[k]) for k in ("fast", "slow"))
    one = lambda card: speed[("lora", card, 1, plan["seq"])]                            # noqa: E731
    most = lambda card: speed[("lora", card, big // plan["seq"], plan["seq"])]          # noqa: E731
    assert one(fast["id"])["tok_s"] < at("lora", fast["id"])["tok_s"] < most(fast["id"])["tok_s"] and not most(slow["id"])["ok"]
    say = {
        "n_cards": WORDS[len(d["cards"])], "n_ways": WORDS[len(d["methods"])],
        "repo": d["model"]["repo"], "total": d["model"]["total_text"], "trained": lora["trained_text"], "share": lora["share_text"],
        "name_lora": lora["name"], "name_qlora": qlora["name"], "name_full": full["name"],
        "what_lora": lora["what"], "what_qlora": qlora["what"], "what_full": full["what"],
        "warmup": str(plan["warmup"]), "timed": str(plan["timed"]), "seq": plan["seq_text"],
        "ran": str(s["ran"]), "combinations": str(s["combinations"]), "days": listed(sorted({c["day"] for c in d["cards"]})),
        "plan": d["sources"]["plan"], "code": d["sources"]["code"],
        "full_min": s["full_min_text"], "full_card": s["full_cards"][0], "light_all": s["light_all_text"], "nowhere": s["nowhere_text"],
        "spread": str(max(n["peak_spread_gb"] for n in need.values() if n["peak_spread_gb"] is not None)),
        "memories": listed([f"{c['short']} {c['memory_text']} GB" for c in d["cards"]]),
        "size_small": need[("lora", small)]["tokens_text"], "size_mid": need[("lora", mid)]["tokens_text"], "size_big": need[("lora", big)]["tokens_text"],
        "lora_small": need[("lora", small)]["peak_text"], "lora_mid": need[("lora", mid)]["peak_text"], "lora_big": need[("lora", big)]["peak_text"],
        "qlora_small": need[("qlora", small)]["peak_text"], "qlora_mid": need[("qlora", mid)]["peak_text"], "qlora_big": need[("qlora", big)]["peak_text"],
        "speed_tokens": s["speed_tokens_text"], "fast": s["fast"], "slow": s["slow"], "ratio": s["fast_over_slow_text"],
        "speeds_lora": listed([f"{at('lora', c['id'])['tok_s_text']}{' tokens a second' if i == 0 else ''} on the {c['short']}" for i, c in enumerate(d["cards"])]),
        "fast_single": one(fast["id"])["tok_s_text"], "fast_busy_single": one(fast["id"])["busy_text"], "fast_many": most(fast["id"])["tok_s_text"], "many": str(big // plan["seq"]),
        "slow_single": one(slow["id"])["tok_s_text"], "slow_mid": at("lora", slow["id"])["tok_s_text"],
        "full_speed": at("full", the_full["id"])["tok_s_text"],
        "qlora_low": s["qlora_low_text"], "qlora_high": s["qlora_high_text"],
        "full_loss": s["full_first_loss_text"], "lora_loss": s["lora_first_loss_text"],
        "ended_higher": str(s["full_ended_higher"]), "full_cells": str(s["full_cells"]),
    }
    return {"d": d, "say": say, "by_memory": by_memory, "shown": shown}


# ---------------------------------------------------------------------------------------------
# figures and tables


def ways_figure(b: dict) -> str:
    """How many numbers each way trains, to one scale: the light ways are a sliver."""
    rows = [(m["name"], m["trained"], ("all " if m["all"] else "") + m["trained_text"], not m["all"]) for m in b["d"]["methods"]]
    return f'<div class="bars">{bar_rows(rows)}</div>'


def memory_figure(b: dict) -> str:
    """The most memory each step needed, with a line at each card's memory. One scale for all three ways."""
    d = b["d"]
    keys = legend(("dash", "what a card has, from the left: " + ", ".join(f"{c['short']} {c['memory_text']} GB" for c in b["by_memory"])), ("look", "every number trained"))
    rows = ""
    for m in d["methods"]:
        rows += title(m["name"]) + bar_rows(
            [(f"{n['tokens_text']} tokens in a step: {n['fits_text']}", n["peak_gb"], f"{n['peak_text']} GB" if n["peak_text"] else "none", m["all"]) for n in m["need"]],
            top=d["memory_axis"]["max"], ref=[c["memory_gb"] for c in b["by_memory"]])
    return f'{keys}<div class="bars stacked">{rows}</div>'


def speed_figure(b: dict) -> str:
    """Per number of texts in a step: every way on every card. One scale for all choices."""
    d, plan = b["d"], b["d"]["plan"]
    keys = legend(("look", f"the {b['say']['fast']}"))
    options = []
    for size in d["sizes"]:
        if size["tokens"] not in d["speed_sizes"]:
            continue
        rows = ""
        for m in d["methods"]:
            mine = {x["card"]: x for x in m["speed"] if (x["batch"], x["seq_len"]) == (size["texts"], plan["seq"])}
            rows += title(m["name"]) + bar_rows([(c["short"], mine[c["id"]]["tok_s"], mine[c["id"]]["tok_s_text"] or "does not fit", c["short"] == b["say"]["fast"]) for c in d["cards"]],
                                                top=d["speed_axis"]["max"])
        options.append((f"{size['texts']} text{'s' if size['texts'] > 1 else ''}", f'<div class="bars">{rows}</div>'))
    first = [s for s in d["speed_sizes"]].index(b["shown"])
    return switch("texts", "Texts in one step", options, keys, first=first)


def loss_figure(b: dict) -> str:
    say = b["say"]
    rows = [(say["name_lora"], float(say["lora_loss"]), say["lora_loss"], False), (say["name_full"], float(say["full_loss"]), say["full_loss"], True)]
    return f'<div class="bars">{bar_rows(rows)}</div>'


def tables(b: dict) -> dict[str, str]:
    d = b["d"]
    memory = [[m["name"], f"{n['tokens_text']} ({', '.join(n['shapes'])})", n["peak_text"] or "not measured", n["fits_text"]] for m in d["methods"] for n in m["need"]]
    rows = []
    for m in d["methods"]:
        for sh in [x for x in m["speed"] if x["card"] == d["cards"][0]["id"]]:
            cells = [next(x for x in m["speed"] if x["card"] == c["id"] and x["shape"] == sh["shape"]) for c in d["cards"]]
            ran = [x for x in cells if x["ok"]]
            rows.append([m["name"], sh["shape"], *[x["tok_s_text"] if x["ok"] else "does not fit" for x in cells], f"{ran[-1]['peak_text']} GB" if ran else "not measured"])
    return {"table_memory": table(["Way of training", "Tokens in a step (texts × tokens each)", "Most memory in use, GB", "Fits"], memory, text=2),
            "table_speed": table(["Way of training", "Texts × tokens each", *[f"{c['short']}: tokens a second" for c in d["cards"]], "Most memory in use"], rows, text=2)}


def page(d: dict) -> str:
    b = picked(d)
    values = {**b["say"], **tables(b), "fig_ways": ways_figure(b), "fig_memory": memory_figure(b), "fig_speed": speed_figure(b), "fig_loss": loss_figure(b)}
    return fill(TEMPLATE, values, "Made by scripts/build_tune.py from scripts/tune_page.html and results/raw_finetune/.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_tune.py")


if __name__ == "__main__":
    raise SystemExit(main())
