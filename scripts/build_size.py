"""Build docs/size.html from the size records.

    python scripts/build_size.py            # write docs/size.html
    python scripts/build_size.py --check    # fail if the page is not what the records give

`build()` is the page's data; `page()` puts it into the words of scripts/size_page.html. The
page needs no script in the browser.

Everything comes from results/raw_size/<bits>/<card>/ through `gpubench.size.report`, the same
program that wrote the reports next to the records. Numbers that the page prints are formatted
here, once. Memory is in GB of 10^9 bytes, as on the other pages and in the cards' names; the
server's log, the plan and the reports state GiB.

The records are three separate comparisons, and the page keeps them apart: part A (four sizes
with 16-bit weights on an A40 and an A100), part B (three sizes with 16-bit weights on an H200)
and part C (three sizes with 4-bit weights on an A40 and an A100). Every speed is a multiple of
the 7B model of the same job.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench import compress, size  # noqa: E402
from gpubench.gpus import GPUS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plain_page import WORDS, bar_rows, esc, fill, legend, listed, stack_row, switch, table, write_or_check  # noqa: E402

RAW = ROOT / "results" / "raw_size"
OUT = ROOT / "docs" / "size.html"
TEMPLATE = Path(__file__).resolve().parent / "size_page.html"
ALONE = "short/1"         # the load of the first figure: one short question at a time
# directory of the records, card, part of the plan, plan file
RUNS = [("16bit", "a40", "A", "plan_size"), ("16bit", "a100", "A", "plan_size"), ("16bit", "h200", "B", "plan_size_h200"),
        ("4bit", "a40", "C", "plan_size_4bit"), ("4bit", "a100", "C", "plan_size_4bit")]
CARDS = ("a40", "a100", "h200")
PROMPTS = {"short": "Short question", "long": "Long text"}
EXPECTED = {"weights_gib": "Size of the weights in memory, GiB", "right answers": "Right answers", "cache_tokens": "Room for conversations, tokens"}
FULL = "long/16"         # the load that needs room for 16 long conversations at once


def gb(gib: float) -> float:
    return gib * 2**30 / 1e9


def one(x: float) -> str:
    return f"{x:.1f}"


def span(values: list[float], form: str = "{:.2f}") -> str:
    """One number when all round to the same, else "low to high"."""
    lo, hi = form.format(min(values)), form.format(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def label(model: str) -> str:
    return model.split("-")[1].upper()                      # qwen2.5-7b-gptq-int4 -> 7B


def build() -> dict:
    listed = yaml.safe_load((ROOT / "configs" / "models_size.yaml").read_text())
    models, left_out = listed["models"], listed["left_out"]
    plans = {name: yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text()) for name in {r[3] for r in RUNS}}
    rid = lambda d, c: f"{d}/{c}"                           # noqa: E731
    reports = {rid(d, c): size.report(RAW / d / c, plans[p], models) for d, c, _, p in RUNS}
    assert all(r["complete"] and (RAW / k / "COMPLETE").exists() for k, r in reports.items()), "a run is not complete"
    rows = {k: {v["model"]: v for v in r["variants"]} for k, r in reports.items()}
    envs = {k: json.loads((RAW / k / "env.json").read_text()) for k in reports}
    short = {c: GPUS[c]["short"] for c in CARDS}
    name = {m: f"{label(m)}, {spec['bits']} bit" for m, spec in models.items()}
    plan0 = plans["plan_size"]
    assert len({(p["output_tokens"], p["repeats"], p["quality"]["passes"], p["quality"]["max_tokens"], p["compare"]["speed_margin"],
                 p["compare"]["long_tokens"], p["compare"]["busy_below"]) for p in plans.values()}) == 1, "the page describes one way of measuring"

    cards = []
    for c in CARDS:
        env = next(e for k, e in envs.items() if k.endswith("/" + c))
        total = env["gpu"]["memory_total_mib"] * 2**20 / 1e9
        cards.append({"id": c, "short": short[c], "vram_gb": GPUS[c]["vram_gb"], "memory_gb": round(total, 2), "memory_text": one(total)})
    total = {c["id"]: c["memory_gb"] for c in cards}

    runs = []
    for d, c, part, p in RUNS:
        k, plan = rid(d, c), plans[p]
        bits = rows[k][reports[k]["baseline"]]["bits"]
        runs.append({"id": k, "part": part, "card": c, "bits": bits, "name": f"{short[c]}, {bits} bit", "plan": f"configs/{p}.yaml",
                     "baseline": reports[k]["baseline"], "models": [v["model"] for v in reports[k]["variants"]],
                     "day": envs[k]["started_utc"][:10], "driver": envs[k]["gpu"]["driver_version"], "code": envs[k]["harness_version"][:7],
                     "alpha_text": f"{plan['compare']['alpha']:g}", "steps": len(plan["compare"]["steps"])})
    run = {r["id"]: r for r in runs}

    # the sizes: the weights of a model take the same memory on every card it ran on
    sizes = []
    for m, spec in models.items():
        seen = {rows[k][m]["weights_gib"] for k in rows if m in rows[k]}
        assert len(seen) == 1, m
        w = gb(seen.pop())
        sizes.append({"key": m, "label": label(m), "bits": spec["bits"], "name": name[m], "repo": spec["repo"],
                      "params_text": f"{spec['params_b']:.1f}", "weights_gb": round(w, 2), "weights_text": one(w),
                      "on": [short[c] for c in CARDS if any(m in rows[k] for k in rows if k.endswith("/" + c))]})
    weights = {s["key"]: s for s in sizes}

    # memory: the weights, the room for conversations (the key/value cache) and the rest of the card
    fits = {r["model"]: r["cards"] for r in size.fit(models, plan0["max_model_len"], plan0["compare"]["long_tokens"])}
    memory = []
    for k, r in reports.items():
        c = run[k]["card"]
        for v in r["variants"]:
            w, room = gb(v["weights_gib"]), gb(v["cache_gib"])
            memory.append({"run": k, "card": c, "model": v["model"], "weights_gb": round(w, 2), "room_gb": round(room, 2), "room_text": one(room),
                           "rest_gb": round(total[c] - w - room, 2), "rest_text": one(total[c] - w - room),
                           "room_tokens": v["cache_tokens"], "room_tokens_text": f"{v['cache_tokens']:,}", "long_at_once": v["long_at_once"],
                           "worked_out": fits[v["model"]][c]["long_at_once"]})
    mem = {(m["run"], m["model"]): m for m in memory}
    # where the arithmetic of the plan and the server disagree for a size larger than 7B, the server gave one long conversation fewer
    off = [m for m in memory if m["worked_out"] != m["long_at_once"] and models[m["model"]]["params_b"] > models[plan0["compare"]["baseline"]]["params_b"]]
    assert off and all(m["worked_out"] - m["long_at_once"] == 1 for m in off)
    # a size that was not run on a card: because its weights alone are more than the card has, or because the plan did not ask for it
    no_fit, not_run = [], {}
    for c in CARDS:
        ran = {m for k in rows if k.endswith("/" + c) for m in rows[k]}
        for m in models:
            if m in ran:
                continue
            if weights[m]["weights_gb"] > total[c]:
                no_fit.append({"card": c, "model": m, "weights_text": weights[m]["weights_text"]})
            else:
                not_run.setdefault(c, []).append(m)
    assert {(x["card"], x["model"]) for x in no_fit} == {("a40", "qwen2.5-32b"), ("a100", "qwen2.5-32b")}, "the page says which size no small card holds"

    # speed: every load of the plans, as a multiple of the 7B speed of the same job
    first = RUNS[0]
    base0 = reports[rid(first[0], first[1])]["baseline"]
    tokens = {p: statistics.median(r["prompt_tokens"] for r in compress.jsonl(RAW / first[0] / first[1] / f"{base0}__vllm" / "requests.jsonl") if r["prompt"] == p)
              for p in PROMPTS}
    loads = []
    for cell in rows[rid(first[0], first[1])][base0]["cells"]:
        p, users = cell.split("/")
        loads.append({"key": cell, "prompt": p, "users": int(users), "name": PROMPTS[p], "sub": "1 request at a time" if users == "1" else f"{users} requests at once"})
    assert all(list(v["cells"]) == [x["key"] for x in loads] for r in reports.values() for v in r["variants"]), "every run has the same loads"
    speed = []
    for k, r in reports.items():
        for v in r["variants"]:
            own = v["model"] == r["baseline"]
            for cell, s in v["cells"].items():
                speed.append({"run": k, "model": v["model"], "load": cell, "tok_s": round(s["tok_s"], 1), "tok_s_text": f"{s['tok_s']:,.0f}",
                              "low_text": f"{s['low']:,.0f}", "high_text": f"{s['high']:,.0f}",
                              "ratio": None if own else round(s["ratio"], 3), "ratio_text": None if own else f"{s['ratio']:.2f}" if s["ratio"] < 2 else one(s["ratio"]),
                              "busy": s["card_busy"], "busy_text": f"{s['gpu_util']:.0f}",
                              # fewer long conversations fit than this load sends: the others wait, and the cell measures a full card
                              "full": cell == FULL and v["long_at_once"] < next(x["users"] for x in loads if x["key"] == FULL)})
    sp = {(s["run"], s["model"], s["load"]): s for s in speed}
    larger = [s for s in speed if s["ratio"] is not None and models[s["model"]]["params_b"] > models[base0]["params_b"]]
    smaller = [s for s in speed if s["ratio"] is not None and models[s["model"]]["params_b"] < models[base0]["params_b"]]
    assert max(s["ratio"] for s in larger) < 1 < min(s["ratio"] for s in smaller), "larger sizes are slower than 7B and smaller ones faster, in every cell"
    assert not any(s["full"] for s in smaller) and all(s["busy"] for s in larger), "only small sizes leave the card idle; only large ones fill it"
    top = 2 * math.ceil(max(s["ratio"] for s in smaller) / 2 + 0.05)
    axes = {"larger": {"max": 1, "ticks": [0, 0.25, 0.5, 0.75, 1], "tick_texts": ["0", "0.25", "0.5", "0.75", "1"]},
            "smaller": {"max": top, "ticks": list(range(0, top + 1, 2)), "tick_texts": [str(t) for t in range(0, top + 1, 2)]}}
    spread = max((s["high"] - s["low"]) / s["tok_s"] for r in reports.values() for v in r["variants"] for s in v["cells"].values())

    # answers: how many of the questions are right, and the replies that were not a letter at all
    questions = reports[rid(first[0], first[1])]["steps"][0]["questions"]
    answers = []
    for k, r in reports.items():
        for v in r["variants"]:
            again = v["changed_by_itself"]
            assert v["questions"] == questions
            answers.append({"run": k, "model": v["model"], "right": v["right"], "no_letter": v["no_letter"], "wrong_letter": questions - v["right"] - v["no_letter"],
                            "right_again": again["correct_after"], "letters_again": again["letter_changed"]})
    ans = {(a["run"], a["model"]): a for a in answers}
    steps = []
    for k, r in reports.items():
        for s in r["steps"]:
            lo, hi = (100 * x for x in s["interval"])
            steps.append({"run": k, "part": run[k]["part"], "from": s["from"], "to": s["to"], "before": s["correct_before"], "after": s["correct_after"],
                          "lost": s["lost"], "gained": s["gained"], "net": s["net_gained"], "points_text": one(100 * s["net_gained"] / questions),
                          "low_text": one(lo), "high_text": one(hi), "p": round(s["p"], 5), "p_text": "under 0.001" if s["p"] < 0.001 else f"{s['p']:.3f}",
                          "seen": s["seen"], "would_show_text": one(100 * s["would_show"]), "alpha_text": run[k]["alpha_text"]})
    assert all(s["net"] > 0 for s in steps) and questions % 3 == 0, "the page speaks of gains"

    # one line per step up in size: what it costs in memory and speed, and what it gains in right answers, on every card that has both sizes
    short_loads = [x["key"] for x in loads if x["prompt"] == "short"]
    ladder = []
    for a, b in dict.fromkeys((s["from"], s["to"]) for s in steps):
        on = [k for k in rows if a in rows[k] and b in rows[k]]
        slow = [rows[k][b]["cells"][c]["tok_s"] / rows[k][a]["cells"][c]["tok_s"] for k in on for c in short_loads
                if rows[k][a]["cells"][c]["card_busy"] and rows[k][b]["cells"][c]["card_busy"]]
        mine = [s for s in steps if (s["from"], s["to"]) == (a, b)]
        assert len({s["seen"] for s in mine}) == 1, "the cards disagree about a step: the page says they agree"
        ladder.append({"from": a, "to": b, "bits": models[b]["bits"], "cards": [short[run[k]["card"]] for k in on],
                       "params_times_text": one(models[b]["params_b"] / models[a]["params_b"]),
                       "weights_from_text": weights[a]["weights_text"], "weights_to_text": weights[b]["weights_text"],
                       "weights_times_text": one(weights[b]["weights_gb"] / weights[a]["weights_gb"]),
                       "speed_text": span(slow), "speed_cells": len(slow), "speed_all": len(on) * len(short_loads),
                       "long_text": ", ".join(f"{mem[(k, a)]['long_at_once']} to {mem[(k, b)]['long_at_once']} on the {short[run[k]['card']]}" for k in on),
                       "before_text": span([s["before"] for s in mine], "{:d}"), "after_text": span([s["after"] for s in mine], "{:d}"),
                       "net_text": span([s["net"] for s in mine], "{:d}"), "points_text": span([100 * s["net"] / questions for s in mine], "{:.1f}"),
                       "seen": mine[0]["seen"], "would_show_text": span([float(s["would_show_text"]) for s in mine], "{:.1f}"),
                       "p_text": ", ".join(s["p_text"] for s in mine)})

    # the smallest size and the form of the answer
    tiny = min(models, key=lambda m: models[m]["params_b"])
    nxt = next(s["to"] for s in steps if s["from"] == tiny)
    letter = []
    for k in rows:
        if tiny not in rows[k]:
            continue
        lo = {r["id"]: r for r in compress.jsonl(RAW / k / f"{tiny}__vllm" / "quality.jsonl")}
        hi = {r["id"]: r for r in compress.jsonl(RAW / k / f"{nxt}__vllm" / "quality.jsonl")}
        gained = [i for i in lo if not lo[i]["correct"] and hi[i]["correct"]]
        st = next(s for s in steps if s["run"] == k and s["from"] == tiny)
        assert len(gained) == st["gained"]
        letter.append({"card": short[run[k]["card"]], "no_letter": ans[(k, tiny)]["no_letter"], "letters": questions - ans[(k, tiny)]["no_letter"],
                       "right": ans[(k, tiny)]["right"], "gained": st["gained"], "gained_no_letter": sum(lo[i]["predicted"] is None for i in gained)})
    assert all(a["no_letter"] == 0 for a in answers if a["model"] != tiny), "the page says that every other size always gave a letter"

    # set side by side although the plan did not: 16 bits against 4 bits. Never within one job.
    def pair(k1: str, m1: str, k2: str, m2: str) -> dict:
        p = compress.pair(compress.jsonl(RAW / k1 / f"{m1}__vllm" / "quality.jsonl"), compress.jsonl(RAW / k2 / f"{m2}__vllm" / "quality.jsonl"), 0.025)
        return {"right_a": p["correct_before"], "right_b": p["correct_after"], "only_a": p["lost"], "only_b": p["gained"], "letters": p["letter_changed"],
                "p_text": f"{p['p']:.3f}", "seen": p["seen"]}
    big16, big4, mid16 = "qwen2.5-32b", "qwen2.5-32b-gptq-int4", "qwen2.5-14b"
    across = []
    for c in ("a40", "a100"):
        a, b = rid("16bit", c), rid("4bit", c)
        row = pair(a, mid16, b, big4)
        row.update({"kind": "same card", "a": mid16, "b": big4, "card_a": short[c], "card_b": short[c],
                    "long_a": mem[(a, mid16)]["long_at_once"], "long_b": mem[(b, big4)]["long_at_once"],
                    "alone_text": f"{rows[b][big4]['cells']['short/1']['tok_s'] / rows[a][mid16]['cells']['short/1']['tok_s']:.2f}",
                    "crowd_text": f"{rows[b][big4]['cells']['short/64']['tok_s'] / rows[a][mid16]['cells']['short/64']['tok_s']:.2f}"})
        across.append(row)
    for c in ("a40", "a100"):
        row = pair(rid("4bit", c), big4, rid("16bit", "h200"), big16)
        row.update({"kind": "other card", "a": big4, "b": big16, "card_a": short[c], "card_b": short["h200"]})
        across.append(row)
    # the same model with the same weights on another card: how many letters that alone changes
    noise = []
    for m in (reports[rid("16bit", "h200")]["baseline"], mid16):
        here = {r["id"]: r["predicted"] for r in compress.jsonl(RAW / "16bit" / "h200" / f"{m}__vllm" / "quality.jsonl")}
        for c in ("a40", "a100"):
            there = {r["id"]: r["predicted"] for r in compress.jsonl(RAW / "16bit" / c / f"{m}__vllm" / "quality.jsonl")}
            noise.append(sum(here[i] != there[i] for i in here))

    # what was written down beforehand (configs/plan_size*.yaml), next to what came out
    expected = []
    for k, r in reports.items():
        for v in r["variants"]:
            for e in v["expected"]:
                what = e["what"]
                if what.startswith("speed "):
                    load = next(x for x in loads if x["key"] == what.split(" ")[1])
                    text = f"Speed against {label(r['baseline'])}: {load['name'].lower()}, {load['sub']}"
                else:
                    text = EXPECTED[what]
                got = e["measured"]
                expected.append({"run": k, "part": run[k]["part"], "card": short[run[k]["card"]], "model": v["model"], "what": text, "kind": what.split(" ")[0],
                                 "range_text": f"{e['low']:,} to {e['high']:,}" if what in ("cache_tokens", "right answers") else f"{e['low']:g} to {e['high']:g}",
                                 "measured_text": f"{got:.2f}" if isinstance(got, float) else f"{got:,}",
                                 "verdict": "as expected" if e["as_expected"] else "above the range" if got > e["high"] else "below the range"})
    missed = [e for e in expected if e["verdict"] != "as expected"]
    assert {(e["model"], e["kind"], e["verdict"]) for e in missed} == {("qwen2.5-0.5b", "speed", "above the range"), ("qwen2.5-1.5b", "right", "above the range")}, \
        "the page's sentences about the missed ranges name these two"

    # the 7B model on the H200 against the published serving run of that card
    old: dict[str, list[float]] = {}
    for r in compress.jsonl(ROOT / "results" / "raw" / "h200" / f"{base0}__vllm" / "repeats.jsonl"):
        old.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
    gaps = [100 * (1 - s["tok_s"] / statistics.mean(old[cell])) for cell, s in rows[rid("16bit", "h200")][base0]["cells"].items()]
    earlier = json.loads((ROOT / "results" / "raw" / "h200" / "env.json").read_text())
    assert min(gaps) > 0 and earlier["gpu"]["driver_version"] != run[rid("16bit", "h200")]["driver"]

    # the page's fixed sentences rest on these
    idle = [s for s in speed if not s["busy"]]
    assert {(s["run"], s["model"]) for s in idle} == {(rid("16bit", "a100"), tiny)}, "the page says where the card was not the limit"
    full = [s for s in speed if s["full"]]
    assert {(s["run"], s["model"]) for s in full} == {(rid("16bit", "a40"), mid16), (rid("16bit", "a100"), mid16), (rid("4bit", "a40"), big4), (rid("4bit", "a100"), big4)}
    seven_fourteen = [s for s in steps if (label(s["from"]), label(s["to"])) == ("7B", "14B")]
    fourteen_thirty = [s for s in steps if (label(s["from"]), label(s["to"])) == ("14B", "32B")]
    assert len(seven_fourteen) == 5 and not any(s["seen"] for s in seven_fourteen), "the page says that no card told 7B from 14B"
    assert len(fourteen_thirty) == 3 and all(s["seen"] for s in fourteen_thirty), "the page says that every card told 14B from 32B"
    assert all(s["seen"] for s in steps if models[s["from"]]["params_b"] < models[base0]["params_b"]), "the page says the small sizes differ clearly"
    assert not any(x["seen"] for x in across if x["kind"] == "other card") and all(x["seen"] for x in across if x["kind"] == "same card")
    b_step = next(s for s in fourteen_thirty if s["part"] == "B")
    # "about twice the memory, about half as fast", "about half", "about a quarter": the words the page uses for these numbers
    doubling = [x for x in ladder if 1.8 <= float(x["params_times_text"]) <= 2.3]
    assert len(doubling) == 4 and all(1.8 <= float(x["weights_times_text"]) <= 2.3 for x in doubling)
    assert all(0.45 <= float(v) <= 0.6 for x in doubling for v in x["speed_text"].split(" to "))
    assert all(0.2 < x["no_letter"] / questions < 0.3 for x in letter), "about a quarter of the replies"
    ratio = lambda k, m, cells: [sp[(k, m, c)]["ratio"] for c in cells]          # noqa: E731
    all_loads = [x["key"] for x in loads]
    r16, r4, rb = [rid("16bit", c) for c in ("a40", "a100")], [rid("4bit", c) for c in ("a40", "a100")], rid("16bit", "h200")
    half = [x for k in r16 + [rb] for x in ratio(k, mid16, short_loads)] + [x for k in r4 for x in ratio(k, "qwen2.5-14b-gptq-int4", short_loads)]
    quarter = ratio(rb, big16, all_loads) + [x for k in r4 for x in ratio(k, big4, short_loads)]
    assert 0.4 <= min(half) and max(half) <= 0.6 and 0.2 <= min(quarter) and max(quarter) <= 0.33
    return {
        "family": {"name": "Qwen2.5 Instruct", "engine": "vLLM " + envs[rid(first[0], first[1])]["packages"]["vllm"], "questions": questions,
                   "long_tokens_text": f"{plan0['compare']['long_tokens']:,}", "base": base0, "base_label": label(base0)},
        "cards": cards, "runs": runs, "sizes": sizes, "memory": memory, "no_fit": no_fit,
        "not_run": {c: [name[m] for m in ms] for c, ms in not_run.items()},
        "loads": loads, "speed": speed, "axes": axes, "answers": answers,
        "answers_axis": {"max": questions, "ticks": list(range(0, questions + 1, questions // 3))}, "steps": steps, "ladder": ladder, "letter": letter, "across": across, "expected": expected,
        "prompt_tokens": {p: f"{round(t, -1):,.0f}" for p, t in tokens.items()},
        "plan": {"output_tokens": plan0["output_tokens"], "repeats": plan0["repeats"], "rounds": plan0["quality"]["passes"],
                 "reply_tokens": plan0["quality"]["max_tokens"], "busy_below": plan0["compare"]["busy_below"], "full_users": next(x["users"] for x in loads if x["key"] == FULL)},
        "say": {
            "tiny": label(tiny), "next": label(nxt), "mid": label(mid16), "big": label(big16),
            "tiny_fewer_text": f"{models[base0]['params_b'] / models[tiny]['params_b']:.0f}",
            "half_text": span(half), "quarter_text": span(quarter),
            "tiny_fast": {short[run[k]["card"]]: span(ratio(k, tiny, all_loads), "{:.1f}") for k in r16},
            "next_fast": {short[run[k]["card"]]: span(ratio(k, nxt, all_loads), "{:.1f}") for k in r16},
            "idle": [{"card": short[run[s["run"]]["card"]], "load": s["load"], "busy_text": s["busy_text"]} for s in idle],
            "full": [{"card": short[run[s["run"]]["card"]], "model": name[s["model"]], "holds": mem[(s["run"], s["model"])]["long_at_once"]} for s in full],
            "spread_text": f"{math.ceil(1000 * spread) / 10:.1f}",
            "mid_long": {short[run[k]["card"]]: mem[(k, mid16)]["long_at_once"] for k in r16 + [rb]},
            "base_long": {short[run[k]["card"]]: mem[(k, base0)]["long_at_once"] for k in r16 + [rb]},
            "big_long": mem[(rb, big16)]["long_at_once"], "big_worked_out": mem[(rb, big16)]["worked_out"],
            "big4_long": {short[run[k]["card"]]: mem[(k, big4)]["long_at_once"] for k in r4},
            "off_by_one": [f"{name[m['model']]} on the {short[m['card']]}" for m in off],
            "b_p_text": b_step["p_text"], "b_alpha_text": b_step["alpha_text"], "b_lost": b_step["lost"], "b_gained": b_step["gained"],
            "would_show_text": span([float(s["would_show_text"]) for s in seven_fourteen], "{:.1f}"),
            "not_excluded_text": one(max(float(s["high_text"]) for s in seven_fourteen)),
            "noise_text": span(noise, "{:d}"),
            "expected_held": len(expected) - len(missed), "expected_all": len(expected),
            "left_out": [{"label": label(m), "licence": spec["license"]} for m, spec in left_out.items()],
            "licence": models[base0]["license"],
            "h200_gap_text": span(gaps, "{:.0f}"), "h200_gap_exact_text": f"{min(gaps):.1f} to {max(gaps):.1f}",
            "h200_earlier_day": earlier["started_utc"][:10], "h200_earlier_driver": earlier["gpu"]["driver_version"], "h200_driver": run[rb]["driver"],
            "days": span([r["day"] for r in runs], "{}"),
        },
        "sources": {"records": "results/raw_size/", "plans": "configs/plan_size.yaml, configs/plan_size_h200.yaml and configs/plan_size_4bit.yaml",
                    "code": "gpubench/size.py", "first": "results/raw/h200/"},
    }


def picked(d: dict) -> dict:
    """For the page: the numbers of its sentences, picked out of the data, and the data by key."""
    s, fam = d["say"], d["family"]
    sizes = {x["key"]: x for x in d["sizes"]}
    card = {c["id"]: c for c in d["cards"]}
    right = {(a["run"], a["model"]): a["right"] for a in d["answers"]}
    ladder = {(x["from"], x["to"], x["bits"]): x for x in d["ladder"]}
    tiny, nxt, base, mid, big = "qwen2.5-0.5b", "qwen2.5-1.5b", fam["base"], "qwen2.5-14b", "qwen2.5-32b"
    assert [sizes[k]["label"] for k in (tiny, nxt, base, mid, big)] == [s["tiny"], s["next"], fam["base_label"], s["mid"], s["big"]]
    a40, a100 = d["letter"]
    same = [x for x in d["across"] if x["kind"] == "same card"]
    other = [x for x in d["across"] if x["kind"] == "other card"]
    misses = [e for e in d["expected"] if e["verdict"] != "as expected"]
    load = {x["key"]: x for x in d["loads"]}
    say = {
        "tiny": s["tiny"], "next": s["next"], "base": fam["base_label"], "mid": s["mid"], "big": s["big"],
        "family": fam["name"], "engine": fam["engine"], "days": s["days"], "questions": str(fam["questions"]), "long_tokens": fam["long_tokens_text"],
        "n_sizes": WORDS[len({x["label"] for x in d["sizes"]})], "n_cards": WORDS[len(d["cards"])],
        "small_cards": listed(sizes[mid]["on"][:2]), "big_card": sizes[big]["on"][0],
        "half": s["half_text"], "quarter": s["quarter_text"], "tiny_fewer": s["tiny_fewer_text"],
        "tiny_fast_a40": s["tiny_fast"]["A40"], "tiny_fast_a100": s["tiny_fast"]["A100"],
        "next_fast_a40": s["next_fast"]["A40"], "next_fast_a100": s["next_fast"]["A100"],
        "mid_long": listed([s["mid_long"]["A40"], s["mid_long"]["A100"]]), "base_long": listed([s["base_long"]["A40"], s["base_long"]["A100"]]),
        "big_long": str(s["big_long"]), "big4_long": listed([s["big4_long"]["A40"], s["big4_long"]["A100"]]),
        "right_small": listed([right[("16bit/a40", k)] for k in (tiny, nxt, base)]),
        "more_16": ladder[(base, mid, 16)]["net_text"], "more_4": ladder[("qwen2.5-7b-gptq-int4", "qwen2.5-14b-gptq-int4", 4)]["net_text"],
        "would_show": s["would_show_text"], "not_excluded": s["not_excluded_text"], "b_p": s["b_p_text"], "b_alpha": s["b_alpha_text"],
        "reply_tokens": str(d["plan"]["reply_tokens"]),
        "no_letter": listed([a40["no_letter"], a100["no_letter"]]), "letters": listed([a40["letters"], a100["letters"]]),
        "letter_right": listed([a40["right"], a100["right"]]),
        "gained_a40": str(a40["gained"]), "gained_a100": str(a100["gained"]), "gained_no_letter_a40": str(a40["gained_no_letter"]), "gained_no_letter_a100": str(a100["gained_no_letter"]),
        "x_right_a": str(same[0]["right_a"]), "x_right_b": str(same[0]["right_b"]), "x_p": same[0]["p_text"],
        "x_long": listed([f"{x['long_b']} against {x['long_a']}" for x in same]),
        "x_alone": listed([x["alone_text"] for x in same]), "x_crowd": listed([x["crowd_text"] for x in same]),
        "x_crowd_users": str(max(x["users"] for x in d["loads"])),
        "y_right_a": str(other[0]["right_a"]), "y_right_b": str(other[0]["right_b"]), "y_p": other[0]["p_text"], "noise": s["noise_text"],
        "held": str(s["expected_held"]), "ranges": str(s["expected_all"]), "n_misses": WORDS[len(misses)],
        "left_out": listed([x["label"] for x in s["left_out"]]), "left_out_licences": listed([x["licence"] for x in s["left_out"]]), "licence": s["licence"],
        "h200_gap": s["h200_gap_exact_text"], "h200_earlier_day": s["h200_earlier_day"], "h200_driver": s["h200_driver"], "h200_earlier_driver": s["h200_earlier_driver"],
        "full_users": str(d["plan"]["full_users"]), "full_cases": listed([f"{x['model']} on the {x['card']}" for x in s["full"]]),
        "full_holds": "; ".join(f"{x['model']} on the {x['card']}: {x['holds']}" for x in s["full"]),
        "spread": s["spread_text"], "repeats": str(d["plan"]["repeats"]), "output_tokens": str(d["plan"]["output_tokens"]),
        "short_tokens": d["prompt_tokens"]["short"], "long_prompt_tokens": d["prompt_tokens"]["long"], "busy_below": str(d["plan"]["busy_below"]),
        "idle": listed([f"{load[x['load']]['users']} short questions at once (busy {x['busy_text']} % of the time)" for x in s["idle"]]), "idle_card": s["idle"][0]["card"],
        "off_by_one": listed(s["off_by_one"]), "rounds": WORDS[d["plan"]["rounds"]],
        "not_run": listed(d["not_run"]["h200"]), "plans": d["sources"]["plans"],
    }
    assert {x["card"] for x in s["idle"]} == {say["idle_card"]} and len({(x["right_a"], x["right_b"], x["p_text"]) for x in same}) == 1
    assert len({(x["right_a"], x["right_b"], x["p_text"]) for x in other}) == 1 and all(e["verdict"] == "above the range" for e in misses)
    return {"d": d, "say": say, "sizes": sizes, "card": card, "misses": misses}



# ---------------------------------------------------------------------------------------------
# figures and tables


def cost_figure(b: dict) -> str:
    """Per run: what each size takes in memory, and how fast it wrote against the middle size."""
    d, sizes = b["d"], b["sizes"]
    speed = {(x["run"], x["model"], x["load"]): x for x in d["speed"]}
    options = []
    for run in d["runs"]:
        memory = bar_rows([(sizes[m]["label"], sizes[m]["weights_gb"], f"{sizes[m]['weights_text']} GB", m == run["baseline"]) for m in run["models"]])
        rows = []
        for m in run["models"]:
            x = speed[(run["id"], m, ALONE)]
            rows.append((sizes[m]["label"], 1.0, "the measure", True) if m == run["baseline"] else (sizes[m]["label"], x["ratio"], f"{x['ratio_text']} times", False))
        options.append((run["name"], f'<div class="pair"><div class="bars"><p class="bars-title">The model itself, GB</p>{memory}</div>'
                                     f'<div class="bars"><p class="bars-title">Speed, times the {b["say"]["base"]}</p>{bar_rows(rows)}</div></div>'))
    return switch("cost", "Card and weights", options, first=next(i for i, r in enumerate(d["runs"]) if len(sizes[r["models"][-1]]["on"]) == 1))


def memory_figure(b: dict) -> str:
    d, sizes, card = b["d"], b["sizes"], b["card"]
    keys = legend(("main", "the model itself"), ("look", "room for conversations"), ("light", "software and a safety margin"))
    options = []
    for c in d["cards"]:
        rows = []
        for m in d["memory"]:
            if m["card"] == c["id"]:
                rows.append(stack_row(sizes[m["model"]]["name"], [(m["weights_gb"], "main"), (m["room_gb"], "look"), (m["rest_gb"], "light")], c["memory_gb"],
                                      str(m["long_at_once"])))
        for x in d["no_fit"]:
            if x["card"] == c["id"]:
                rows.append(f'<div class="bar-row"><span class="bar-name">{esc(sizes[x["model"]]["name"])}: does not fit, the model alone takes {x["weights_text"]} GB</span>'
                            f'<span class="bar-track none"></span><span class="bar-val">none</span></div>')
        options.append((f"{c['short']}, {c['memory_text']} GB", f'<div class="bars stacked">{"".join(rows)}</div>'))
    return switch("fit", "Card", options, keys)


def answers_figure(b: dict) -> str:
    d, sizes = b["d"], b["sizes"]
    step = {(x["run"], x["to"]): x for x in d["steps"]}
    options = []
    for run in d["runs"]:
        rows = []
        for a in d["answers"]:
            if a["run"] == run["id"]:
                st = step.get((run["id"], a["model"]))
                said = "" if st is None else f": {'a gain over' if st['seen'] else 'no difference seen from'} {sizes[st['from']]['label']}"
                rows.append((sizes[a["model"]]["label"] + said, a["right"], f"{a['right']} right", st is not None and not st["seen"]))
        options.append((run["name"], f'<div class="bars stacked">{bar_rows(rows, top=d["family"]["questions"])}</div>'))
    return switch("right", "Card and weights", options)


def letter_figure(b: dict) -> str:
    d = b["d"]
    wrong = {a["run"]: a["wrong_letter"] for a in d["answers"] if a["model"] == "qwen2.5-0.5b"}
    keys = legend(("main", "right"), ("light", "a wrong letter"), ("look", "no letter"))
    rows = []
    for x in d["letter"]:
        run = f"16bit/{x['card'].lower()}"
        rows.append(stack_row(f"{x['card']}: replies of {b['say']['tiny']} without a letter", [(x["right"], "main"), (wrong[run], "light"), (x["no_letter"], "look")],
                              d["family"]["questions"], f"{x['no_letter']} of {d['family']['questions']}"))
        rows.append(stack_row(f"{x['card']}: questions {b['say']['next']} gained where {b['say']['tiny']} gave no letter", [(x["gained"] - x["gained_no_letter"], "light"), (x["gained_no_letter"], "look")],
                              x["gained"], f"{x['gained_no_letter']} of {x['gained']}"))
    return f'{keys}<div class="bars stacked">{"".join(rows)}</div>'


def across_figure(b: dict) -> str:
    d, sizes = b["d"], b["sizes"]
    options = []
    for x in d["across"]:
        if x["kind"] != "same card":
            continue
        far = next(y for y in d["across"] if y["kind"] == "other card" and y["card_a"] == x["card_a"])
        rows = [(f"{sizes[x['a']]['name']}: room for {x['long_a']} long conversations", x["right_a"], f"{x['right_a']} right", False),
                (f"{sizes[x['b']]['name']}: room for {x['long_b']} long conversations", x["right_b"], f"{x['right_b']} right", True),
                (f"{sizes[far['b']]['name']}, on the {far['card_b']}", far["right_b"], f"{far['right_b']} right", False)]
        options.append((x["card_a"], f'<div class="bars stacked">{bar_rows(rows, top=d["family"]["questions"])}</div>'))
    return switch("across", "Card", options)


def tables(b: dict) -> dict[str, str]:
    d, sizes = b["d"], b["sizes"]
    run = {r["id"]: r for r in d["runs"]}
    load = {x["key"]: x for x in d["loads"]}
    name = lambda k: esc(sizes[k]["name"])                                                          # noqa: E731
    short = lambda k: sizes[k]["label"]                                                             # noqa: E731
    parts = {}
    for r in d["runs"]:
        parts.setdefault(r["part"], []).append(r)
    out = {"table_parts": table(["Comparison", "Weights", "Sizes", "Cards"],
                                [[p, f"{rs[0]['bits']} bit", listed([short(m) for m in rs[0]["models"]]), listed([b["card"][r["card"]]["short"] for r in rs])] for p, rs in parts.items()], text=4)}
    out["table_ladder"] = table(["One step up", "Parameters, times as many", "The model itself, GB", "Speed, times the smaller size"],
                                [[f"{short(x['from'])} to {short(x['to'])}, {x['bits']} bit ({listed(x['cards'])})", x["params_times_text"], f"{x['weights_from_text']} to {x['weights_to_text']}", x["speed_text"]] for x in d["ladder"]])
    rows = []
    for x in d["speed"]:
        note = "; card full" if x["full"] else ("" if x["busy"] else f"; card busy {x['busy_text']} % of the time")
        rows.append([esc(run[x["run"]]["name"]), short(x["model"]), f"{load[x['load']]['name']}, {load[x['load']]['sub']}",
                     f"{x['tok_s_text']} tokens a second" + (f" ({x['ratio_text']} times){note}" if x["ratio_text"] else " (the measure)")])
    out["table_speed"] = table(["Card and weights", "Size", "Load", "Speed"], rows, text=3)
    out["table_memory"] = table(["Card and weights", "Size", "The model itself, GB", "Room for conversations, GB", "Long conversations at once (worked out beforehand)"],
                                [[esc(run[m["run"]]["name"]), short(m["model"]), sizes[m["model"]]["weights_text"], m["room_text"], f"{m['long_at_once']} ({m['worked_out']})"] for m in d["memory"]], text=2)
    out["table_steps"] = table(["Card", "Step", "Right: smaller, larger", "Only smaller, only larger right", "Gain in a hundred (range allowed)", "p (p to stay under)", "Gain that would show"],
                               [[f"{x['part']} · {b['card'][run[x['run']]['card']]['short']}", f"{short(x['from'])} to {short(x['to'])}, {run[x['run']]['bits']} bit",
                                 f"{x['before']}, {x['after']}", f"{x['lost']}, {x['gained']}", f"{'<b>' if not x['seen'] else ''}{x['points_text']} ({x['low_text']} to {x['high_text']}){'</b>: no difference seen' if not x['seen'] else ': a gain'}",
                                 f"{x['p_text']} ({x['alpha_text']})", x["would_show_text"]] for x in d["steps"]], text=2)
    out["table_across"] = table(["First", "Second", "Right: first, second", "Only first, only second right; p"],
                                [[f"{name(x['a'])}, {x['card_a']}", f"{name(x['b'])}, {x['card_b']}", f"{x['right_a']}, {x['right_b']}",
                                  f"{x['only_a']}, {x['only_b']}; {x['p_text']}: {'the second has more right' if x['seen'] else 'no difference seen'}"] for x in d["across"]], text=2)
    cell = lambda e: [f"{e['card']}, {name(e['model'])}: {esc(e['what'][0].lower() + e['what'][1:])}", e["range_text"],              # noqa: E731
                      e["measured_text"] if e["verdict"] == "as expected" else f"<b>{e['measured_text']}</b>"]
    out["table_misses"] = table(["What", "Expected", "Measured"], [cell(e) for e in b["misses"]])
    out["table_expected"] = table(["What", "Expected", "Measured"], [cell(e) for e in d["expected"]])
    return out


def page(d: dict) -> str:
    b = picked(d)
    values = {**b["say"], **tables(b), "fig_cost": cost_figure(b), "fig_memory": memory_figure(b), "fig_answers": answers_figure(b),
              "fig_letter": letter_figure(b), "fig_across": across_figure(b)}
    return fill(TEMPLATE, values, "Made by scripts/build_size.py from scripts/size_page.html and results/raw_size/.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_size.py")


if __name__ == "__main__":
    raise SystemExit(main())
