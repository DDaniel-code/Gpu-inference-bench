"""Build docs/size-plain.html: the model-size results in the plain layout, as a trial.

    python scripts/build_size_plain.py            # write docs/size-plain.html
    python scripts/build_size_plain.py --check    # fail if the page is not what the data gives

The page shows the same results as docs/size.html and takes every number from the same place:
`build_size.build()`, which also writes that page's data. Nothing is worked out again here; a
number is printed as that data has it. The words are in scripts/size_plain_page.html. The page
needs no script in the browser; its switches are radio buttons.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_size  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "size_plain_page.html"
OUT = ROOT / "docs" / "size-plain.html"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
ALONE = "short/1"                                   # the load of the first figure: one short question at a time


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def listed(items: list[str]) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def build() -> dict:
    """The size page's own data, and the sentences' numbers picked out of it."""
    d = build_size.build()
    s, fam = d["say"], d["family"]
    size = {x["key"]: x for x in d["sizes"]}
    card = {c["id"]: c for c in d["cards"]}
    right = {(a["run"], a["model"]): a["right"] for a in d["answers"]}
    ladder = {(x["from"], x["to"], x["bits"]): x for x in d["ladder"]}
    tiny, nxt, base, mid, big = "qwen2.5-0.5b", "qwen2.5-1.5b", fam["base"], "qwen2.5-14b", "qwen2.5-32b"
    assert [size[k]["label"] for k in (tiny, nxt, base, mid, big)] == [s["tiny"], s["next"], fam["base_label"], s["mid"], s["big"]]
    a40, a100 = d["letter"]
    same = [x for x in d["across"] if x["kind"] == "same card"]
    other = [x for x in d["across"] if x["kind"] == "other card"]
    misses = [e for e in d["expected"] if e["verdict"] != "as expected"]
    load = {x["key"]: x for x in d["loads"]}
    say = {
        "tiny": s["tiny"], "next": s["next"], "base": fam["base_label"], "mid": s["mid"], "big": s["big"],
        "family": fam["name"], "engine": fam["engine"], "days": s["days"], "questions": str(fam["questions"]), "long_tokens": fam["long_tokens_text"],
        "n_sizes": WORDS[len({x["label"] for x in d["sizes"]})], "n_cards": WORDS[len(d["cards"])],
        "small_cards": listed(size[mid]["on"][:2]), "big_card": size[big]["on"][0],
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
    return {"d": d, "say": say, "size": size, "card": card, "misses": misses}


# ---------------------------------------------------------------------------------------------
# figures: bars made of HTML, so that they fit a narrow screen without a second drawing


def bar_rows(rows: list[tuple[str, float, str, bool]], top: float | None = None) -> str:
    """Horizontal bars: name, length, printed value, and whether this is the one to look at."""
    top = top or max(r[1] for r in rows)
    return "".join(f'<div class="bar-row"><span class="bar-name">{esc(name)}</span><span class="bar-track"><i class="bar{" look" if look else ""}" style="width:{100 * value / top:.1f}%"></i></span>'
                   f'<span class="bar-val">{esc(text)}</span></div>' for name, value, text, look in rows)


def stack_row(name: str, parts: list[tuple[float, str]], total: float, text: str) -> str:
    """One bar in several parts: (length, kind) with kind one of main, look, light."""
    segs = "".join(f'<i class="seg {kind}" style="width:{100 * v / total:.2f}%"></i>' for v, kind in parts if v > 0)
    return f'<div class="bar-row"><span class="bar-name">{esc(name)}</span><span class="bar-track stack">{segs}</span><span class="bar-val">{esc(text)}</span></div>'


def switch(name: str, label: str, options: list[tuple[str, str]], legend: str = "", first: int = 0) -> str:
    """Views to choose from with radio buttons; `first` is the one shown when the page opens."""
    radios = "".join(f'<input type="radio" name="{name}" id="{name}-{i}"{" checked" if i == first else ""}><label for="{name}-{i}">{esc(text)}</label>' for i, (text, _) in enumerate(options))
    views = "".join(f'<div class="view">{view}</div>' for _, view in options)
    return f'<div class="switch" role="group" aria-label="{esc(label)}">{radios}{legend}<div class="views">{views}</div></div>'


def table(head: list[str], rows: list[list[str]], text: int = 1) -> str:
    """A table whose first `text` columns are words (set left) and whose other columns are numbers."""
    return f'<table class="loose t{text}{" wide" if len(head) > 4 else ""}"><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def cost_figure(b: dict) -> str:
    """Per run: what each size takes in memory, and how fast it wrote against the middle size."""
    d, size = b["d"], b["size"]
    speed = {(x["run"], x["model"], x["load"]): x for x in d["speed"]}
    options = []
    for run in d["runs"]:
        memory = bar_rows([(size[m]["label"], size[m]["weights_gb"], f"{size[m]['weights_text']} GB", m == run["baseline"]) for m in run["models"]])
        rows = []
        for m in run["models"]:
            x = speed[(run["id"], m, ALONE)]
            rows.append((size[m]["label"], 1.0, "the measure", True) if m == run["baseline"] else (size[m]["label"], x["ratio"], f"{x['ratio_text']} times", False))
        options.append((run["name"], f'<div class="pair"><div class="bars even"><p class="bars-title">The model itself, GB</p>{memory}</div>'
                                     f'<div class="bars even"><p class="bars-title">Speed, times the {b["say"]["base"]}</p>{bar_rows(rows)}</div></div>'))
    return switch("cost", "Card and weights", options, first=next(i for i, r in enumerate(d["runs"]) if len(size[r["models"][-1]]["on"]) == 1))


def memory_figure(b: dict) -> str:
    d, size, card = b["d"], b["size"], b["card"]
    legend = ('<div class="legend"><span class="key"><i class="box main"></i>the model itself</span><span class="key"><i class="box look"></i>room for conversations</span>'
              '<span class="key"><i class="box light"></i>software and a safety margin</span></div>')
    options = []
    for c in d["cards"]:
        rows = []
        for m in d["memory"]:
            if m["card"] == c["id"]:
                rows.append(stack_row(size[m["model"]]["name"], [(m["weights_gb"], "main"), (m["room_gb"], "look"), (m["rest_gb"], "light")], c["memory_gb"],
                                      str(m["long_at_once"])))
        for x in d["no_fit"]:
            if x["card"] == c["id"]:
                rows.append(f'<div class="bar-row"><span class="bar-name">{esc(size[x["model"]]["name"])}: does not fit, the model alone takes {x["weights_text"]} GB</span>'
                            f'<span class="bar-track none"></span><span class="bar-val">none</span></div>')
        options.append((f"{c['short']}, {c['memory_text']} GB", f'<div class="bars even stacked">{"".join(rows)}</div>'))
    return switch("fit", "Card", options, legend)


def answers_figure(b: dict) -> str:
    d, size = b["d"], b["size"]
    step = {(x["run"], x["to"]): x for x in d["steps"]}
    options = []
    for run in d["runs"]:
        rows = []
        for a in d["answers"]:
            if a["run"] == run["id"]:
                st = step.get((run["id"], a["model"]))
                said = "" if st is None else f": {'a gain over' if st['seen'] else 'no difference seen from'} {size[st['from']]['label']}"
                rows.append((size[a["model"]]["label"] + said, a["right"], f"{a['right']} right", st is not None and not st["seen"]))
        options.append((run["name"], f'<div class="bars even stacked">{bar_rows(rows, top=d["family"]["questions"])}</div>'))
    return switch("right", "Card and weights", options)


def letter_figure(b: dict) -> str:
    d = b["d"]
    wrong = {a["run"]: a["wrong_letter"] for a in d["answers"] if a["model"] == "qwen2.5-0.5b"}
    legend = ('<div class="legend"><span class="key"><i class="box main"></i>right</span><span class="key"><i class="box light"></i>a wrong letter</span>'
              '<span class="key"><i class="box look"></i>no letter</span></div>')
    rows = []
    for x in d["letter"]:
        run = f"16bit/{x['card'].lower()}"
        rows.append(stack_row(f"{x['card']}: replies of {b['say']['tiny']} without a letter", [(x["right"], "main"), (wrong[run], "light"), (x["no_letter"], "look")],
                              d["family"]["questions"], f"{x['no_letter']} of {d['family']['questions']}"))
        rows.append(stack_row(f"{x['card']}: questions {b['say']['next']} gained where {b['say']['tiny']} gave no letter", [(x["gained"] - x["gained_no_letter"], "light"), (x["gained_no_letter"], "look")],
                              x["gained"], f"{x['gained_no_letter']} of {x['gained']}"))
    return f'{legend}<div class="bars even stacked">{"".join(rows)}</div>'


def across_figure(b: dict) -> str:
    d, size = b["d"], b["size"]
    options = []
    for x in d["across"]:
        if x["kind"] != "same card":
            continue
        far = next(y for y in d["across"] if y["kind"] == "other card" and y["card_a"] == x["card_a"])
        rows = [(f"{size[x['a']]['name']}: room for {x['long_a']} long conversations", x["right_a"], f"{x['right_a']} right", False),
                (f"{size[x['b']]['name']}: room for {x['long_b']} long conversations", x["right_b"], f"{x['right_b']} right", True),
                (f"{size[far['b']]['name']}, on the {far['card_b']}", far["right_b"], f"{far['right_b']} right", False)]
        options.append((x["card_a"], f'<div class="bars even stacked">{bar_rows(rows, top=d["family"]["questions"])}</div>'))
    return switch("across", "Card", options)


def tables(b: dict) -> dict[str, str]:
    d, size = b["d"], b["size"]
    run = {r["id"]: r for r in d["runs"]}
    load = {x["key"]: x for x in d["loads"]}
    name = lambda k: esc(size[k]["name"])                                                          # noqa: E731
    label = lambda k: size[k]["label"]                                                             # noqa: E731
    parts = {}
    for r in d["runs"]:
        parts.setdefault(r["part"], []).append(r)
    out = {"table_parts": table(["Comparison", "Weights", "Sizes", "Cards"],
                                [[p, f"{rs[0]['bits']} bit", listed([label(m) for m in rs[0]["models"]]), listed([b["card"][r["card"]]["short"] for r in rs])] for p, rs in parts.items()], text=4)}
    out["table_ladder"] = table(["One step up", "Parameters, times as many", "The model itself, GB", "Speed, times the smaller size"],
                                [[f"{label(x['from'])} to {label(x['to'])}, {x['bits']} bit ({listed(x['cards'])})", x["params_times_text"], f"{x['weights_from_text']} to {x['weights_to_text']}", x["speed_text"]] for x in d["ladder"]])
    rows = []
    for x in d["speed"]:
        note = "; card full" if x["full"] else ("" if x["busy"] else f"; card busy {x['busy_text']} % of the time")
        rows.append([esc(run[x["run"]]["name"]), label(x["model"]), f"{load[x['load']]['name']}, {load[x['load']]['sub']}",
                     f"{x['tok_s_text']} tokens a second" + (f" ({x['ratio_text']} times){note}" if x["ratio_text"] else " (the measure)")])
    out["table_speed"] = table(["Card and weights", "Size", "Load", "Speed"], rows, text=3)
    out["table_memory"] = table(["Card and weights", "Size", "The model itself, GB", "Room for conversations, GB", "Long conversations at once (worked out beforehand)"],
                                [[esc(run[m["run"]]["name"]), label(m["model"]), size[m["model"]]["weights_text"], m["room_text"], f"{m['long_at_once']} ({m['worked_out']})"] for m in d["memory"]], text=2)
    out["table_steps"] = table(["Card", "Step", "Right: smaller, larger", "Only smaller, only larger right", "Gain in a hundred (range allowed)", "p (p to stay under)", "Gain that would show"],
                               [[f"{x['part']} · {b['card'][run[x['run']]['card']]['short']}", f"{label(x['from'])} to {label(x['to'])}, {run[x['run']]['bits']} bit",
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


def page(b: dict) -> str:
    fill = {**b["say"], **tables(b), "fig_cost": cost_figure(b), "fig_memory": memory_figure(b), "fig_answers": answers_figure(b),
            "fig_letter": letter_figure(b), "fig_across": across_figure(b)}
    used = set()

    def put(m: re.Match) -> str:
        used.add(m.group(1))
        return str(fill[m.group(1)])

    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", put, TEMPLATE.read_text())
    assert used == set(fill), sorted(set(fill) - used)
    first, rest = text.split("\n", 1)
    return first + "\n<!-- Made by scripts/build_size_plain.py from scripts/size_plain_page.html and the data of docs/size.html. Do not edit. -->\n" + rest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = page(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print(f"{OUT.relative_to(ROOT)} is not what the data gives: run scripts/build_size_plain.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted):,} characters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
