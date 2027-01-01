"""Build docs/compress.html from the compression records.

    python scripts/build_compress.py            # write docs/compress.html
    python scripts/build_compress.py --check    # fail if the page is not what the records give

`build()` is the page's data; `page()` puts it into the words of scripts/compress_page.html. The
page needs no script in the browser.

Everything comes from results/raw_compress/<card>/ through `gpubench.compress.report`, the same
program that wrote the reports next to the records. Numbers that the page prints are formatted
here, once. Memory is in GB of 10^9 bytes, as on the other pages and in the cards' names; the
server's log and the reports state GiB.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench import compress  # noqa: E402
from gpubench.gpus import GPUS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plain_page import WORDS, bar_rows, esc, fill, legend, listed, stack_row, switch, table, write_or_check  # noqa: E402

RAW = ROOT / "results" / "raw_compress"
OUT = ROOT / "docs" / "compress.html"
TEMPLATE = Path(__file__).resolve().parent / "compress_page.html"
ALONE, CROWD, HEAVY = "short/1", "short/64", "long/16"     # the three loads that the sentences name
CARDS = ("a40", "a100")
JUDGE = "a40"            # the card the plan judges the answers on
PROMPTS = {"short": "Short question", "long": "Long text"}
# what each version is, in plain words; {bits} and {base} are filled in from configs/models_compress.yaml
WHAT = {
    "base": "The model as its maker published it, with {bits} bits for each number. It is the model of the other pages.",
    "packed": "The maker's own smaller version: the numbers of the model's large tables are stored with {bits} bits each instead of "
              "{base}. The method that chose the shorter numbers is called GPTQ.",
}
EXPECTED = {"weights_gib": "Size of the weights in memory, GiB", "net_lost": "Right answers lost, of {questions} questions"}


def gb(gib: float) -> float:
    return gib * 2**30 / 1e9


def one(x: float) -> str:
    return f"{x:.1f}"


def span(values: list[float], form: str = "{:.1f}") -> str:
    """One number when all round to the same, else "low to high"."""
    lo, hi = form.format(min(values)), form.format(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def build() -> dict:
    plan = yaml.safe_load((ROOT / "configs" / "plan_compress.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs" / "models_compress.yaml").read_text())["models"]
    reports = {c: compress.report(RAW / c, plan) for c in CARDS}
    assert all(r["complete"] and (RAW / c / "COMPLETE").exists() for c, r in reports.items()), "a run is not complete"
    rows = {c: {v["model"]: v for v in r["variants"]} for c, r in reports.items()}
    names = [s["model"] for s in plan["stages"]]
    base = plan["compare"]["baseline"]
    packed = [n for n in names if n != base]
    bits = {n: models[n]["bits"] for n in names}
    label = {n: f"{bits[n]} bit" for n in names}
    envs = {c: json.loads((RAW / c / "env.json").read_text()) for c in CARDS}
    earlier = {c: json.loads((ROOT / "results" / "raw" / c / "env.json").read_text()) for c in CARDS}
    short = {c: GPUS[c]["short"] for c in CARDS}

    cards = [{"id": c, "short": short[c], "vram_gb": GPUS[c]["vram_gb"],
              "memory_gb": round(envs[c]["gpu"]["memory_total_mib"] * 2**20 / 1e9, 2), "memory_text": one(envs[c]["gpu"]["memory_total_mib"] * 2**20 / 1e9),
              "day": envs[c]["started_utc"][:10], "code": envs[c]["harness_version"][:7],
              "driver": envs[c]["gpu"]["driver_version"], "earlier_driver": earlier[c]["gpu"]["driver_version"], "earlier_day": earlier[c]["started_utc"][:10]}
             for c in CARDS]

    # the versions: the weights take the same memory on every card
    variants = []
    for n in names:
        sizes = {rows[c][n]["weights_gib"] for c in CARDS}
        assert len(sizes) == 1
        w = gb(sizes.pop())
        w0 = gb(rows[CARDS[0]][base]["weights_gib"])
        variants.append({"key": n, "bits": bits[n], "name": label[n], "repo": models[n]["repo"], "is_base": n == base,
                         "what": (WHAT["base"] if n == base else WHAT["packed"]).format(bits=bits[n], base=bits[base]),
                         "weights_gb": round(w, 2), "weights_text": one(w),
                         "saved_text": None if n == base else one(w0 - w), "smaller_text": None if n == base else one(w0 / w),
                         "kernel": rows[CARDS[0]][n]["kernel"]})

    # memory: weights, working memory for requests (the key/value cache) and the rest of the card
    stages = pd.read_csv(ROOT / "results" / "summary" / "stages.csv")
    stages = stages[(stages.model == base) & (stages.engine == "vllm")].set_index("gpu")
    memory = []
    for c, card in zip(CARDS, cards):
        first = int(stages.loc[c, "kv_cache_tokens"])
        for n in names:
            v = rows[c][n]
            room = v["cache_tokens"] * compress.KV_BYTES / 1e9
            own = rows[c][base]["cache_tokens"]
            memory.append({"card": c, "variant": n, "weights_gb": round(gb(v["weights_gib"]), 2), "room_gb": round(room, 2), "room_text": one(room),
                           "room_tokens": v["cache_tokens"], "room_tokens_text": f"{v['cache_tokens']:,}",
                           "rest_gb": round(card["memory_gb"] - gb(v["weights_gib"]) - room, 2),
                           "rest_text": one(card["memory_gb"] - gb(v["weights_gib"]) - room),
                           "aside_text": f"{gb(v['working_gib']):.2f}", "graph": v["graph"],
                           "more_text": None if n == base else one((v["cache_tokens"] - own) * compress.KV_BYTES / 1e9),
                           "first_more_gb": None if n == base else round((v["cache_tokens"] - first) * compress.KV_BYTES / 1e9, 2),
                           "first_more_pct_text": None if n == base else f"{100 * (v['cache_tokens'] - first) / first:.0f}"})
        card["first_room_tokens_text"] = f"{first:,}"
        card["first_room_text"] = one(first * compress.KV_BYTES / 1e9)
        card["found_text"] = one((rows[c][base]["cache_tokens"] - first) * compress.KV_BYTES / 1e9)
    mem = {(m["card"], m["variant"]): m for m in memory}

    # speed: every load of the plan, as a multiple of the 16-bit speed of the same job
    tokens = {}
    for p in PROMPTS:
        sizes = [r["prompt_tokens"] for r in compress.jsonl(RAW / CARDS[0] / f"{base}__vllm" / "requests.jsonl") if r["prompt"] == p]
        tokens[p] = statistics.median(sizes)
    loads = []
    for cell in rows[CARDS[0]][base]["cells"]:
        p, users = cell.split("/")
        loads.append({"key": cell, "prompt": p, "users": int(users), "name": PROMPTS[p],
                      "sub": "1 request at a time" if users == "1" else f"{users} requests at once"})
    speed = []
    for c in CARDS:
        for n in names:
            for cell, s in rows[c][n]["cells"].items():
                ratio = s.get("ratio", 1.0)
                change = 100 * (ratio - 1)
                speed.append({"card": c, "variant": n, "load": cell, "tok_s": round(s["tok_s"], 1), "tok_s_text": f"{s['tok_s']:,.0f}",
                              "low_text": f"{s['low']:,.0f}", "high_text": f"{s['high']:,.0f}",
                              "ratio": None if n == base else round(ratio, 3), "ratio_text": None if n == base else f"{ratio:.2f}",
                              "verdict": None if n == base else s["verdict"],
                              "change_text": None if n == base else f"{abs(change):.0f} % {'faster' if change > 0 else 'slower'}"})
    sp = {(s["card"], s["variant"], s["load"]): s for s in speed}
    top = max(s["ratio"] for s in speed if s["ratio"] is not None)
    axis = 0.5 * math.ceil(top / 0.5 + 0.2)
    ticks = [0.5 * i for i in range(int(axis / 0.5) + 1)]
    spread = max((s["high"] - s["low"]) / s["tok_s"] for c in CARDS for n in names for s in rows[c][n]["cells"].values())

    # answers: first round against first round, as the plan says; the second round is kept next to it
    stage = {s["model"]: s for s in plan["stages"]}
    read = {c: {n: compress.read_variant(RAW / c, stage[n]) for n in names} for c in CARDS}
    answers = []
    for c in CARDS:
        for n in names:
            v = rows[c][n]
            again = v["changed_by_itself"]
            row = {"card": c, "variant": n, "is_base": n == base, "right": sum(r["correct"] for r in read[c][n]["passes"][0]),
                   "right_again": sum(r["correct"] for r in read[c][n]["passes"][1]),
                   "again_letters": again["letter_changed"], "again_lost": again["lost"], "again_gained": again["gained"]}
            if n != base:
                a = v["answers"]
                second = compress.pair(read[c][base]["passes"][1], read[c][n]["passes"][1], plan["compare"]["alpha"])
                lo, hi = (100 * x for x in a["interval"])
                row.update({"lost": a["lost"], "gained": a["gained"], "net": a["net_lost"], "letters": a["letter_changed"], "seen": a["seen"],
                            "changed": a["lost"] + a["gained"], "p_text": f"{a['p']:.2f}",
                            "low_text": f"{lo:.1f}", "high_text": f"{hi:.1f}", "would_show_text": f"{100 * a['would_show']:.1f}",
                            "second_net": second["net_lost"], "second_lost": second["lost"], "second_gained": second["gained"], "second_seen": second["seen"]})
            answers.append(row)
    ans = {(a["card"], a["variant"]): a for a in answers}
    questions = rows[CARDS[0]][packed[0]]["answers"]["questions"]
    shared = {n: {"lost": len(set.intersection(*(set(rows[c][n]["answers"]["lost_ids"]) for c in CARDS))),
                  "gained": len(set.intersection(*(set(rows[c][n]["answers"]["gained_ids"]) for c in CARDS)))} for n in packed}
    most = max(max(a.get("lost", 0), a.get("gained", 0), a["again_lost"], a["again_gained"]) for a in answers)
    q_axis = 4 * math.ceil((most + 1) / 4)

    # what was written down beforehand (configs/plan_compress.yaml), next to what came out
    expected = []
    for n in packed:
        for i, e in enumerate(rows[CARDS[0]][n]["expected"]):
            got = [rows[c][n]["expected"][i] for c in CARDS]
            what = e["what"]
            if what.startswith("speed "):
                load = next(x for x in loads if x["key"] == what.split(" ")[1])
                text = f"Speed against {label[base]}: {load['name'].lower()}, {load['sub']}"
            else:
                text = EXPECTED[what].format(questions=questions)
            verdicts = []
            for c, g in zip(CARDS, got):
                verdicts.append("as expected" if g["as_expected"] else "above the range" if g["measured"] > g["high"] else "below the range")
            expected.append({"variant": n, "what": text, "kind": what.split(" ")[0], "low": e["low"], "high": e["high"],
                             "range_text": f"{e['low']:g} to {e['high']:g}",
                             "measured": {c: f"{g['measured']:.2f}" if isinstance(g["measured"], float) else str(g["measured"]) for c, g in zip(CARDS, got)},
                             "verdict": {c: v for c, v in zip(CARDS, verdicts)}, "held": all(g["as_expected"] for g in got)})

    # how closely the 16-bit model of these jobs repeats the published serving runs of the same cards
    repeat = 0.0
    for c in CARDS:
        old: dict[str, list[float]] = {}
        for r in compress.jsonl(ROOT / "results" / "raw" / c / f"{base}__vllm" / "repeats.jsonl"):
            old.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
        repeat = max(repeat, max(abs(s["tok_s"] / statistics.median(old[cell]) - 1) for cell, s in rows[c][base]["cells"].items()))
    # the page's fixed sentences rest on these
    assert not any(a.get("seen") or a.get("second_seen") for a in answers), "the page says that no loss was seen"
    assert all(g == "as expected" or (g == "above the range") == (e["kind"] == "speed") for e in expected for g in e["verdict"].values()), \
        "the page says that every miss was on the good side"
    alone, crowd, heavy = loads[0]["key"], "short/64", "long/16"
    assert {alone, crowd, heavy} <= {x["key"] for x in loads} and loads[0]["users"] == 1
    judge = short[JUDGE]
    other = [c for c in CARDS if c != JUDGE][0]
    slower_heavy = [n for n in packed if all(sp[(c, n, heavy)]["verdict"] == "slower" for c in CARDS)]
    assert slower_heavy == [packed[0]], "the page's sentence about the slower case names the 8-bit model on both cards"
    return {
        "model": {"repo": models[base]["repo"], "questions": questions, "engine": "vLLM " + envs[CARDS[0]]["packages"]["vllm"]},
        "cards": cards, "variants": variants, "memory": memory, "loads": loads, "speed": speed, "answers": answers, "expected": expected,
        "prompt_tokens": {p: f"{round(t, -1):,.0f}" for p, t in tokens.items()},
        "plan": {"output_tokens": plan["output_tokens"], "repeats": plan["repeats"], "rounds": plan["quality"]["passes"], "margin_text": f"{100 * plan['compare']['speed_margin']:.0f}"},
        "speed_axis": {"max": axis, "ticks": ticks, "tick_texts": [f"{t:g}" for t in ticks]},
        "answers_axis": {"max": q_axis, "ticks": list(range(0, q_axis + 1, 4))},
        "judge": JUDGE,
        "say": {
            "base": label[base], "packed": [label[n] for n in packed],
            "weights": [next(v["weights_text"] for v in variants if v["key"] == n) for n in names],
            "saved": [next(v["saved_text"] for v in variants if v["key"] == n) for n in packed],
            "judge": judge, "other": short[other],
            "room": [mem[(JUDGE, n)]["room_text"] for n in names],
            "first_more": [span([mem[(c, n)]["first_more_gb"] for c in CARDS]) for n in packed],
            "found": span([float(c["found_text"]) for c in cards]),
            "alone_low": f"{min(sp[(c, n, alone)]['ratio'] for c in CARDS for n in packed):.1f}",
            "alone_high": f"{max(sp[(c, n, alone)]['ratio'] for c in CARDS for n in packed):.1f}",
            "crowd_users": next(x["users"] for x in loads if x["key"] == crowd),
            "crowd_low": f"{min(sp[(c, n, crowd)]['ratio'] for c in CARDS for n in packed):.1f}",
            "crowd_high": f"{max(sp[(c, n, crowd)]['ratio'] for c in CARDS for n in packed):.1f}",
            "heavy_users": next(x["users"] for x in loads if x["key"] == heavy),
            "heavy_slower": {short[c]: f"{100 * (1 - sp[(c, packed[0], heavy)]['ratio']):.0f}" for c in CARDS},
            "heavy_other": {short[c]: sp[(c, packed[1], heavy)]["change_text"] for c in CARDS},
            "spread_text": f"{100 * spread:.1f}", "base_repeat_text": f"{math.ceil(1000 * repeat) / 10:.1f}",
            "right": [ans[(JUDGE, n)]["right"] for n in names],
            "letters": [ans[(JUDGE, n)]["letters"] for n in packed], "changed": [ans[(JUDGE, n)]["changed"] for n in packed],
            "lost": [ans[(JUDGE, n)]["lost"] for n in packed], "gained": [ans[(JUDGE, n)]["gained"] for n in packed],
            "would_show": [ans[(JUDGE, n)]["would_show_text"] for n in packed],
            "ruled_out": [ans[(JUDGE, n)]["high_text"] for n in packed],
            "any_seen": any(a.get("seen") or a.get("second_seen") for a in answers),
            "again_most": max(a["again_letters"] for a in answers),
            "shared": [shared[n] for n in packed],
            "second": {short[c]: {"right": [ans[(c, n)]["right"] for n in names], "right_again": [ans[(c, n)]["right_again"] for n in names],
                                  "net": [ans[(c, n)]["net"] for n in packed], "second_net": [ans[(c, n)]["second_net"] for n in packed]} for c in CARDS},
            "expected_held": sum(e["held"] for e in expected), "expected_all": len(expected),
            "kernel": variants[-1]["kernel"],
        },
        "sources": {"records": "results/raw_compress/", "plan": "configs/plan_compress.yaml", "code": "gpubench/compress.py",
                    "first": "results/summary/stages.csv"},
    }


def picked(d: dict) -> dict:
    """For the page: the numbers of its sentences, picked out of the data, and the data by key."""
    s = d["say"]
    ver = {v["key"]: v for v in d["variants"]}
    card = {c["id"]: c for c in d["cards"]}
    base, eight, four = d["variants"]
    assert base["is_base"] and (eight["bits"], four["bits"]) == (8, 4) and [c["short"] for c in d["cards"]] == [s["judge"], s["other"]]
    ans = {(a["card"], a["variant"]): a for a in d["answers"]}
    mem = {(m["card"], m["variant"]): m for m in d["memory"]}
    speed = {(x["card"], x["variant"], x["load"]): x for x in d["speed"]}
    misses = [e for e in d["expected"] if not e["held"]]
    a, o = d["cards"]                                        # the card the sentences count on, and the other
    sec = s["second"][o["short"]]

    def change(n: int, word: str = "loses") -> str:
        """What a version does against the 16-bit model in one round, in words: a negative loss is a gain."""
        gain = "gains" if word == "loses" else "gained"
        return f"{word} none" if n == 0 else f"{word} {n} right answer{'s' if n > 1 else ''}" if n > 0 else f"{gain} {-n} right answer{'s' if n < -1 else ''}"

    say = {
        "base": base["name"], "eight": eight["name"], "four": four["name"], "questions": str(d["model"]["questions"]), "engine": d["model"]["engine"],
        "card_a": a["short"], "card_o": o["short"], "n_cards": WORDS[len(d["cards"])], "n_versions": WORDS[len(d["variants"])],
        "repos": listed([v["repo"] for v in d["variants"]]), "day": listed(sorted({c["day"] for c in d["cards"]})),
        "w_base": base["weights_text"], "w_eight": eight["weights_text"], "w_four": four["weights_text"],
        "room_base": s["room"][0], "room_eight": s["room"][1], "room_four": s["room"][2],
        "aside_base": mem[(a["id"], base["key"])]["aside_text"], "aside_packed": mem[(a["id"], eight["key"])]["aside_text"],
        "found": s["found"], "first_eight": s["first_more"][0], "first_four": s["first_more"][1],
        "first_starts": "; ".join(f"{c['short']}: {c['first_room_text']} GB on the first start, room for {c['first_room_tokens_text']} tokens" for c in d["cards"]),
        "alone_low": s["alone_low"], "alone_high": s["alone_high"], "crowd_users": str(s["crowd_users"]), "crowd_low": s["crowd_low"], "crowd_high": s["crowd_high"],
        "heavy_users": str(s["heavy_users"]), "heavy_a": s["heavy_slower"][a["short"]], "heavy_o": s["heavy_slower"][o["short"]],
        "heavy_four": listed([f"{s['heavy_other'][c['short']]} on the {c['short']}" for c in d["cards"]]),
        "short_tokens": d["prompt_tokens"]["short"], "long_tokens": d["prompt_tokens"]["long"], "output_tokens": str(d["plan"]["output_tokens"]),
        "repeats": str(d["plan"]["repeats"]), "spread": s["spread_text"], "margin": d["plan"]["margin_text"], "rounds": WORDS[d["plan"]["rounds"]],
        "right_base": str(s["right"][0]), "right_eight": str(s["right"][1]), "right_four": str(s["right"][2]),
        "letters_eight": str(s["letters"][0]), "letters_four": str(s["letters"][1]), "lost_four": str(s["lost"][1]), "gained_four": str(s["gained"][1]),
        "show_eight": s["would_show"][0], "show_four": s["would_show"][1], "again_most": str(s["again_most"]),
        "shared_lost": str(s["shared"][1]["lost"]), "shared_gained": str(s["shared"][1]["gained"]),
        "o_right": str(sec["right"][0]), "o_right_again": str(sec["right_again"][0]),
        "o_first": f"the 8-bit model {change(sec['net'][0])} and the 4-bit model {change(sec['net'][1])}",
        "o_second": f"the 8-bit model {change(sec['second_net'][0])} and the 4-bit model {change(sec['second_net'][1])}",
        "held": str(s["expected_held"]), "ranges": str(s["expected_all"]), "n_misses": WORDS[len(misses)],
        "driver": a["driver"], "earlier_driver": a["earlier_driver"], "base_repeat": s["base_repeat_text"], "plan": d["sources"]["plan"],
    }
    assert len({(c["driver"], c["earlier_driver"]) for c in d["cards"]}) == 1 and all(mem[(c["id"], base["key"])]["aside_text"] == say["aside_base"] for c in d["cards"])
    assert not s["any_seen"] and len(misses) == int(say["ranges"]) - int(say["held"])
    return {"d": d, "say": say, "ver": ver, "card": card, "ans": ans, "mem": mem, "speed": speed, "misses": misses}


# ---------------------------------------------------------------------------------------------
# figures and tables


def weights_figure(b: dict) -> str:
    rows = [(v["name"] + ("" if v["is_base"] else f": {v['smaller_text']} times smaller"), v["weights_gb"], f"{v['weights_text']} GB", False) for v in b["d"]["variants"]]
    return f'<div class="bars stacked">{bar_rows(rows)}</div>'


def memory_figure(b: dict) -> str:
    d = b["d"]
    keys = legend(("main", "the model itself"), ("look", "working memory for requests"), ("light", "software and a safety margin"))
    options = []
    for c in d["cards"]:
        rows = [stack_row(v["name"], [(m["weights_gb"], "main"), (m["room_gb"], "look"), (m["rest_gb"], "light")], c["memory_gb"], f"{m['room_text']} GB")
                for v in d["variants"] for m in [b["mem"][(c["id"], v["key"])]]]
        options.append((f"{c['short']}, {c['memory_text']} GB", f'<div class="bars stacked">{"".join(rows)}</div>'))
    return switch("room", "Card", options, keys)


def speed_figure(b: dict) -> str:
    """Per card: each smaller version against the 16-bit model of the same job, in every load. One scale for both cards."""
    d = b["d"]
    keys = f'<div class="legend"><span class="key"><i class="dash"></i>as fast as {esc(b["say"]["base"])}</span><span class="key"><i class="box look"></i>slower</span></div>'
    options = []
    for c in d["cards"]:
        groups = []
        for v in d["variants"][1:]:
            rows = [(f"{l['name']}, {l['sub']}", x["ratio"], f"{x['ratio_text']} times", x["verdict"] == "slower") for l in d["loads"] for x in [b["speed"][(c["id"], v["key"], l["key"])]]]
            groups.append(f'<div class="bars stacked"><p class="bars-title">{esc(v["name"])}</p>{bar_rows(rows, top=d["speed_axis"]["max"], ref=1)}</div>')
        options.append((c["short"], f'<div class="pair">{"".join(groups)}</div>'))
    return switch("speed", "Card", options, keys)


def answers_figure(b: dict) -> str:
    d = b["d"]
    options = []
    for c in d["cards"]:
        rows = []
        for v in d["variants"]:
            a = b["ans"][(c["id"], v["key"])]
            who = f"{v['name']}, asked a second time" if v["is_base"] else f"{v['name']} against {b['say']['base']}"
            lost, gained = (a["again_lost"], a["again_gained"]) if v["is_base"] else (a["lost"], a["gained"])
            look = v["bits"] == min(x["bits"] for x in d["variants"])
            rows += [(f"{who}: right, then wrong", lost, str(lost), look), (f"{who}: wrong, then right", gained, str(gained), look)]
        options.append((c["short"], f'<div class="bars stacked">{bar_rows(rows, top=d["answers_axis"]["max"])}</div>'))
    return switch("answers", "Card", options)


def tables(b: dict) -> dict[str, str]:
    d, ver, card = b["d"], b["ver"], b["card"]
    load = {x["key"]: x for x in d["loads"]}
    out = {"table_versions": table(["Version", "Published as", "The model itself, GB", "Saved, GB"],
                                   [[v["name"], esc(v["repo"]), v["weights_text"], "the starting point" if v["is_base"] else f"{v['saved_text']}, {v['smaller_text']} times smaller"] for v in d["variants"]], text=2)}
    out["table_memory"] = table(["Card", "Version", "The model itself, GB", "Working memory, GB", "Room in it, tokens", "Set aside by the server, GB"],
                                [[card[m["card"]]["short"], ver[m["variant"]]["name"], ver[m["variant"]]["weights_text"], m["room_text"], m["room_tokens_text"], m["aside_text"]] for m in d["memory"]], text=2)
    out["table_speed"] = table(["Card", "Version", "Load", "Speed"],
                               [[card[x["card"]]["short"], ver[x["variant"]]["name"], f"{load[x['load']]['name']}, {load[x['load']]['sub']}",
                                 f"{x['tok_s_text']} tokens a second" + (f" ({x['ratio_text']} times: {x['verdict']})" if x["ratio_text"] else " (the measure)")] for x in d["speed"]], text=3)
    rows = []
    for a in d["answers"]:
        first = [card[a["card"]]["short"], ver[a["variant"]]["name"], f"{a['right']}, {a['right_again']}"]
        rows.append(first + (["", "", "", "", ""] if a["is_base"] else
                             [str(a["letters"]), f"{a['lost']}, {a['gained']}", str(a["net"]), f"{a['low_text']} to {a['high_text']}", a["would_show_text"]]))
    out["table_answers"] = table(["Card", "Version", "Right of 450: first round, second round", "Answers that changed", "Right then wrong, wrong then right", "Right answers lost",
                                  "Loss the questions allow, in points", "Loss that would most likely have shown, in points"], rows, text=2)

    def cell(e: dict) -> list[str]:
        got = [e["measured"][c["id"]] if e["verdict"][c["id"]] == "as expected" else f"<b>{e['measured'][c['id']]}</b>" for c in d["cards"]]
        return [f"{ver[e['variant']]['name']}: {esc(e['what'][0].lower() + e['what'][1:])}", e["range_text"], *got]

    head = ["What", "Expected", *[c["short"] for c in d["cards"]]]
    out["table_misses"] = table(head, [cell(e) for e in b["misses"]])
    out["table_expected"] = table(head, [cell(e) for e in d["expected"]])
    return out


def page(d: dict) -> str:
    b = picked(d)
    values = {**b["say"], **tables(b), "fig_weights": weights_figure(b), "fig_memory": memory_figure(b), "fig_speed": speed_figure(b), "fig_answers": answers_figure(b)}
    return fill(TEMPLATE, values, "Made by scripts/build_compress.py from scripts/compress_page.html and results/raw_compress/.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return write_or_check(OUT, page(build()), args.check, "scripts/build_compress.py")


if __name__ == "__main__":
    raise SystemExit(main())
