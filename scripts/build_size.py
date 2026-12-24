"""Build the data of docs/size.html from the size records.

    python scripts/build_size.py            # write docs/data/size-data.js
    python scripts/build_size.py --check    # fail if the file is not what the records give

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

RAW = ROOT / "results" / "raw_size"
OUT = ROOT / "docs" / "data" / "size-data.js"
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


def text(data: dict) -> str:
    return ("/* Generated by scripts/build_size.py from results/raw_size/. Do not edit. */\n"
            "window.SIZE_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = text(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print("docs/data/size-data.js is out of date: run scripts/build_size.py")
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted) / 1000:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
