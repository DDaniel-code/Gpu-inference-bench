"""Build the data of docs/compress.html from the compression records.

    python scripts/build_compress.py            # write docs/data/compress-data.js
    python scripts/build_compress.py --check    # fail if the file is not what the records give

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

RAW = ROOT / "results" / "raw_compress"
OUT = ROOT / "docs" / "data" / "compress-data.js"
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


def text(data: dict) -> str:
    return ("/* Generated by scripts/build_compress.py from results/raw_compress/. Do not edit. */\n"
            "window.COMPRESS_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = text(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print("docs/data/compress-data.js is out of date: run scripts/build_compress.py")
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted) / 1000:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
