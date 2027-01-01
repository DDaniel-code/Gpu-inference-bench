"""Build docs/train.html, the page about training a small model from scratch.

    python scripts/build_train.py            # write docs/train.html
    python scripts/build_train.py --check    # fail if the page is not what the records give

The page is written here as finished HTML: the words are in scripts/train_page.html, and every
number, every bar and every line in it is put in by this script from results/raw_train/ through
`gpubench.train_report.report`, the program that wrote the report next to the records. The page
needs no script in the browser; its two switches are radio buttons.
"""
from __future__ import annotations

import argparse
import decimal
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench import train, train_report  # noqa: E402
from gpubench.gpus import GPUS  # noqa: E402

RAW = ROOT / "results" / "raw_train"
TEMPLATE = Path(__file__).resolve().parent / "train_page.html"
OUT = ROOT / "docs" / "train.html"
CARDS = ("a40", "a100", "h200")                     # one run each with the plan's setting; smallest first
AGAIN, FULL = "a40-again", "a40-32bit"              # the repeat and the 32-bit run, both on the A40
LOSS = "loss_32bit"                                 # the loss after the last step, as the page gives it for every run:
#                                                     the finished weights evaluated with 32-bit arithmetic, whatever the run trained with
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
MISS = {"against_smaller": "Speed against the next smaller card", "mixed": "Mixed precision against 32-bit",
        "compiled": "Compiled against not compiled"}
SAMPLE = {"opening": 0, "way": "greedy", "jobs": ("a40", "h200"), "shown_tokens": 60}


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def span(values, form: str = "{:.2f}") -> str:
    """One number when all round to the same, else "low to high"."""
    lo, hi = form.format(min(values)), form.format(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def apart(a: float, b: float) -> str:
    """The distance between two losses, exactly as a reader gets it from the five decimals that the page prints."""
    return str(abs(decimal.Decimal(f"{a:.5f}") - decimal.Decimal(f"{b:.5f}")))


def gb(mib: float) -> float:
    return mib * 2**20 / 1e9                               # GB of 10^9 bytes, as on the other pages; the driver reports MiB


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def build() -> dict:
    """Everything the page shows, as numbers and as the text that is printed."""
    plan = train.load()
    rep = train_report.report(RAW, plan)
    runs, budget = rep["runs"], train.budget(plan)
    assert rep["jobs"] == [*CARDS, AGAIN, FULL] and not rep["not_measured"]
    short = {c: GPUS[c]["short"] for c in CARDS}
    name = {**short, AGAIN: f"{short['a40']}, second run", FULL: f"{short['a40']}, 32-bit"}
    tokens = json.loads((RAW / "prepare" / "tokens.json").read_text())
    evals = {j: lines(RAW / j / "main" / "evals.jsonl") for j in rep["jobs"]}
    exp = {(r["id"], r["card"]): r for r in rep["expected"]}
    cells = {c: {(x["precision"], x["compiled"], x["batch"]): x for x in rep["cells"][c]} for c in CARDS}
    t = plan["train"]
    main = (t["precision"], bool(t["compile"]), t["batch"])
    rates = plan["rates"]

    cards = []
    for c in CARDS:
        r = runs[c]
        env = json.loads((RAW / c / "env.json").read_text())
        cards.append({"id": c, "name": short[c], "memory_gb": gb(env["gpu"]["memory_total_mib"]), "minutes": r["train_s"] / 60, "su": r["su"],
                      "partition": r["partition"], "rate": rates[r["partition"]], "tok_s": r["tok_s"], "loss": r["final"][LOSS],
                      "first_step_s": r["first_step_s"], "step_s": r["step_s_median"], "busy": r["gpu_util_mean"],
                      "peak_gb": gb(r["vram_peak_mib"])})
    by = {c["id"]: c for c in cards}
    h200 = by["h200"]
    other = min(v for k, v in rates.items() if k.startswith(h200["partition"].split("-")[0]))       # the H200's other partition
    h200_other_su = h200["su"] * other / h200["rate"]

    curves = [{"step": e["step"], "tokens_m": e["tokens"] / 1e6,
               **{c: {"loss": evals[c][i]["loss"], "minutes": evals[c][i]["train_s"] / 60} for c in CARDS}}
              for i, e in enumerate(evals[CARDS[0]])]
    assert all([e["step"] for e in evals[c]] == [p["step"] for p in curves] for c in CARDS)
    spread = max(max(p[c]["loss"] for c in CARDS) - min(p[c]["loss"] for c in CARDS) for p in curves)
    level = min(r["level"] for r in rep["levels"])
    at_level = next(r for r in rep["levels"] if r["level"] == level)

    finals = [{"id": j, "name": name[j], "loss": runs[j]["final"][LOSS]} for j in ("a40", AGAIN, "a100", "h200", FULL)]
    allowed_between, allowed_again = exp[("between_cards", "all")]["high"], exp[("again", "a40")]["high"]
    every = [f["loss"] for f in finals]
    l32 = {f["id"]: f["loss"] for f in finals}
    of_cards = [by[c]["loss"] for c in CARDS]
    between, again = apart(max(of_cards), min(of_cards)), apart(l32["a40"], l32[AGAIN])

    settings = []
    for key in cells[CARDS[0]]:
        precision, compiled, batch = key
        label = f"{precision}, {'compiled' if compiled else 'not compiled'}"
        if batch != t["batch"]:
            label += f", {batch} sequences a step"
        settings.append({"precision": precision, "compiled": compiled, "batch": batch, "label": label, "main": key == main,
                         **{c: cells[c][key]["tok_s"] for c in CARDS}})
    ratio = lambda rid: [exp[(rid, c)]["value"] for c in CARDS]                                   # noqa: E731
    b32 = ("32-bit", True, t["batch"])

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(RAW / "prepare" / "tokenizer.json"))
    samples, picked = [], {}
    for j in (*SAMPLE["jobs"], AGAIN):
        picked[j] = next(s for s in json.loads((RAW / j / "main" / "samples.json").read_text())
                         if (s["opening"], s["way"]) == (SAMPLE["opening"], SAMPLE["way"]))
    first, second = (picked[j]["tokens"] for j in SAMPLE["jobs"])
    same = next(i for i, (a, b) in enumerate(zip(first, second)) if a != b)
    agree = {(r["job"], r["opening"], r["way"]): r["same_from_start"] for r in rep["samples"]}
    assert agree[(SAMPLE["jobs"][1], SAMPLE["opening"], SAMPLE["way"])] == same
    for j in SAMPLE["jobs"]:
        ids = picked[j]["tokens"][:SAMPLE["shown_tokens"]]
        samples.append({"id": j, "name": name[j], "opening": picked[j]["opening_text"], "same": tok.decode(ids[:same]), "rest": tok.decode(ids)[len(tok.decode(ids[:same])):]})
        assert tok.decode(picked[j]["tokens"]).startswith(tok.decode(ids)) and tok.decode(ids).startswith(samples[-1]["same"])

    full, mixed = runs[FULL], runs["a40"]
    expected = [{"what": r["what"], "card": "all" if r["card"] == "all" else short[r["card"]], "range": f"{r['low']:g} to {r['high']:g}",
                 "value": train_report.num(r["value"]), "inside": r["inside"], "id": r["id"]} for r in rep["expected"]]
    misses = [{**e, "what": MISS[e["id"]]} for e in expected if not e["inside"]]
    assert all(r["value"] > r["high"] for r in rep["misses"]) and {r["id"] for r in rep["misses"]} <= set(MISS)

    vocab = plan["tokenizer"]["vocab"]
    weights = train.parameters(plan)["all"]
    assert weights == json.loads((RAW / "a40" / "main" / "summary.json").read_text())["weights"]
    times = lambda a, b: by[a]["tok_s"] / by[b]["tok_s"]                                            # noqa: E731
    say = {
        "n_cards": WORDS[len(CARDS)], "n_runs": WORDS[len(rep["jobs"])], "n_settings": WORDS[len(settings)],
        "cards": listed([short[c] for c in CARDS]),
        "minutes": listed([f"{by[c]['minutes']:.1f}" for c in CARDS]),
        "min_a40": f"{by['a40']['minutes']:.1f}",
        **{f"su_{c}": f"{by[c]['su']:.2f}" for c in CARDS},
        **{f"rate_{c}": f"{by[c]['rate']:g}" for c in CARDS},
        "su_h200_other": f"{h200_other_su:.2f}", "rate_h200_other": f"{other:g}",
        "su_h200_over_a40": f"{h200['su'] / by['a40']['su']:.1f}",
        "loss_cards": span([by[c]["loss"] for c in CARDS], "{:.3f}"),
        "mixed_pct": f"{100 * mixed['train_s'] / full['train_s']:.0f}",
        "weights_m": f"{weights / 1e6:.1f}",
        "tokens_m": f"{budget['tokens'] / 1e6:.0f}", "steps": f"{budget['steps']:,}", "tokens_per_step": f"{budget['tokens_per_step']:,}",
        "batch": str(t["batch"]), "ln_vocab": f"{math.log(vocab):.2f}",
        "chars_per_token": f"{tokens['train']['characters_per_token']:.1f}",
        "n_evals": str(len(curves)), "eval_spread": f"{spread:.3f}",
        "level": f"{level:g}", "level_minutes": listed([f"{at_level[c]['train_s'] / 60:.1f}" for c in reversed(CARDS)]),
        "level_cards": listed([short[c] for c in reversed(CARDS)]),
        "x_a100": f"{times('a100', 'a40'):.2f}", "x_h200": f"{times('h200', 'a40'):.1f}",
        "spread_pct": f"{100 * (max(every) - min(every)) / min(every):.1f}",
        "between": between, "again": again, "between_over_again": f"{float(between) / float(again):.1f}",
        "allowed_between": f"{allowed_between:g}", "allowed_again": f"{allowed_again:g}",
        "plan_between": f"{exp[('between_cards', 'all')]['value']:.5f}", "plan_again": f"{exp[('again', 'a40')]['value']:.5f}",
        "own_higher": span([runs[j]["final"]["loss"] - runs[j]["final"][LOSS] for j in (*CARDS, AGAIN)], "{:.4f}"),
        "held_out_m": f"{budget['held_out_tokens'] / 1e6:.0f}", "held_out_all_m": f"{runs['a40']['final']['held_out_tokens'] / 1e6:.1f}",
        "timed_steps": str(plan["grid"]["timed_steps"]),
        "mixed_x": listed([f"{v:.1f}" for v in ratio("mixed")]), "compiled_x": span(ratio("compiled")),
        "a100_32bit_x": f"{cells['a100'][b32]['tok_s'] / cells['a40'][b32]['tok_s']:.2f}",
        "more_pct": span([100 * (v - 1) for v in ratio("batch_256")], "{:.0f}"), "fewer_pct": span([100 * (1 - v) for v in ratio("batch_16")], "{:.0f}"),
        "batch_more": str(max(s["batch"] for s in settings)), "batch_fewer": str(min(s["batch"] for s in settings)),
        "min_32bit": f"{full['train_s'] / 60:.1f}", "x_32bit": f"{full['train_s'] / mixed['train_s']:.1f}",
        "loss_32bit": f"{l32[FULL]:.5f}", "loss_mixed": listed([f"{l32['a40']:.5f}", f"{l32[AGAIN]:.5f}"]),
        "diff_32bit": listed([apart(l32[FULL], l32["a40"]), apart(l32[FULL], l32[AGAIN])]),
        "allowed_32bit": f"{exp[('full_precision', 'a40')]['high']:g}",
        "more_memory": f"{gb(full['vram_peak_mib'] - mixed['vram_peak_mib']):.1f}",
        "sample_tokens": str(plan["samples"]["new_tokens"]), "sample_shown": str(SAMPLE["shown_tokens"]), "sample_same": WORDS[same],
        "sample_same_again": WORDS[agree[(AGAIN, SAMPLE["opening"], SAMPLE["way"])]],
        "inside": str(rep["inside"]), "ranges": str(rep["ranges"]), "n_misses": WORDS[len(misses)],
        "first_step": listed([f"{by[c]['first_step_s']:.0f}" for c in CARDS]), "usual_step": listed([f"{by[c]['step_s']:.2f}" for c in CARDS]),
        "peak_gb": span([by[c]["peak_gb"] for c in CARDS], "{:.0f}"), "h200_gb": f"{h200['memory_gb']:.1f}",
        "busy_h200": f"{h200['busy']:.0f}", "busy_a40": f"{by['a40']['busy']:.0f}",
        "pass_pct": f"{100 * budget['tokens'] / tokens['train']['tokens']:.0f}", "file_tokens_m": f"{tokens['train']['tokens'] / 1e6:.0f}",
        "stories_m": f"{tokens['train']['stories'] / 1e6:.1f}",
    }
    return {"cards": cards, "curves": curves, "loss_axis": [math.floor(min(every) * 10) / 10, math.ceil(curves[0][CARDS[0]]["loss"] * 10) / 10],
            "level": level, "finals": finals, "between": [min(of_cards), max(of_cards)], "between_text": between, "settings": settings,
            "h200_other_su": h200_other_su,
            "precision": [{"id": j, "name": {"a40": "Mixed precision", AGAIN: "Mixed precision, second run", FULL: "32-bit"}[j],
                           "minutes": runs[j]["train_s"] / 60, "loss": l32[j]} for j in ("a40", AGAIN, FULL)],
            "samples": samples, "expected": expected, "misses": misses, "say": say}


# ---------------------------------------------------------------------------------------------
# figures


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def loss_chart(data: dict, view: str, wide: bool) -> str:
    """Held-out loss of the three cards against the text read or against minutes of training."""
    W, H = (720, 380) if wide else (360, 300)
    L, R, T, B = 40, 12 if view == "text" else 30, 22, 34 if view == "text" else 50
    lo, hi = data["loss_axis"]
    curves, cards = data["curves"], data["cards"]
    xmax = curves[-1]["tokens_m"] if view == "text" else max(c["minutes"] for c in cards)
    X = lambda v: L + (W - L - R) * v / xmax                                                       # noqa: E731
    Y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)                                           # noqa: E731
    xof = (lambda p, c: p["tokens_m"]) if view == "text" else (lambda p, c: p[c]["minutes"])
    names = listed([c["name"] for c in cards])
    out = [f'<svg class="chart {"fig-wide" if wide else "fig-narrow"}" viewBox="0 0 {W} {H}" role="img" aria-label="Held-out loss of the {names} against '
           f'{"the text read" if view == "text" else "minutes of training"}">']
    tick = math.ceil(lo * 2) / 2
    while tick <= hi + 1e-9:
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(tick):.1f}" y2="{Y(tick):.1f}"/><text class="tick" x="{L - 8}" y="{Y(tick) + 4:.1f}" text-anchor="end">{tick:.1f}</text>')
        tick += 0.5
    out.append(f'<text class="tick" x="0" y="12">held-out loss</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{Y(lo):.1f}" y2="{Y(lo):.1f}"/>')
    if view == "text":
        step = 100 if wide else 200
        for v in range(0, int(xmax) + 1, step):
            label = f"{v}" if v else "0"
            out.append(f'<text class="tick" x="{X(v):.1f}" y="{Y(lo) + 20:.1f}" text-anchor="{"start" if v == 0 else "middle"}">{label}{" million tokens read" if v == step else ""}</text>')
    else:
        out.append(f'<text class="tick" x="{X(0):.1f}" y="{Y(lo) + 20:.1f}" text-anchor="start">0</text>')
    for c in cards:
        pts = " ".join(f"{X(xof(p, c['id'])):.1f},{Y(p[c['id']]['loss']):.1f}" for p in curves)
        out.append(f'<polyline class="ln ln-{c["id"]}" points="{pts}"/>')
    if view == "minutes":
        for c in cards:
            x, y = X(c["minutes"]), Y(curves[-1][c["id"]]["loss"])
            anchor = "end" if c is cards[0] else "middle"
            out.append(f'<line class="drop" x1="{x:.1f}" x2="{x:.1f}" y1="{y:.1f}" y2="{Y(lo) + 8:.1f}"/><circle class="end end-{c["id"]}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"/>')
            out.append(f'<text class="name" x="{x + (4 if anchor == "end" else 0):.1f}" y="{Y(lo) + 24:.1f}" text-anchor="{anchor}">{c["name"]}</text>'
                       f'<text class="tick" x="{x + (4 if anchor == "end" else 0):.1f}" y="{Y(lo) + 40:.1f}" text-anchor="{anchor}">{c["minutes"]:.1f} min</text>')
        for c in cards:
            for p in curves:
                q = p[c["id"]]
                out.append(f'<circle class="hit" cx="{X(q["minutes"]):.1f}" cy="{Y(q["loss"]):.1f}" r="7"><title>{c["name"]}, step {p["step"]:,}: loss {q["loss"]:.3f} after {q["minutes"]:.1f} min</title></circle>')
    else:
        half = (X(curves[1]["tokens_m"]) - X(curves[0]["tokens_m"])) / 2
        for p in curves:
            said = ", ".join(f"{c['name']} {p[c['id']]['loss']:.3f}" for c in cards)
            out.append(f'<rect class="hit" x="{X(p["tokens_m"]) - half:.1f}" y="{T}" width="{2 * half:.1f}" height="{H - T - B}"><title>After {p["tokens_m"]:.0f} million tokens (step {p["step"]:,}): {said}</title></rect>')
    out.append("</svg>")
    return "".join(out)


def loss_figure(data: dict) -> str:
    legend = "".join(f'<span class="key"><i class="swatch sw-{c["id"]}"></i>{c["name"]}</span>' for c in data["cards"])
    views = "".join(f'<div class="view">{loss_chart(data, v, True)}{loss_chart(data, v, False)}</div>' for v in ("text", "minutes"))
    return ('<div class="switch" role="group" aria-label="What the loss is drawn against">'
            '<input type="radio" name="loss-x" id="loss-x-text" checked><label for="loss-x-text">against text read</label>'
            '<input type="radio" name="loss-x" id="loss-x-minutes"><label for="loss-x-minutes">against minutes</label>'
            f'<div class="legend">{legend}</div><div class="views">{views}</div></div>')


def loss_table(data: dict) -> str:
    head = "<tr><th>Step</th>" + "".join(f"<th>{c['name']}</th>" for c in data["cards"]) + "</tr>"
    rows = "".join(f"<tr><td>{p['step']:,}</td>" + "".join(f"<td>{p[c['id']]['loss']:.3f}</td>" for c in data["cards"]) + "</tr>" for p in data["curves"])
    return f"<table>{head}{rows}</table>"


def bar_rows(rows: list[tuple[str, float, str, bool]], ghost: float | None = None) -> str:
    """Horizontal bars: name, length, printed value, and whether this is the one to look at."""
    top = max(r[1] for r in rows)
    out = []
    for name, value, text, look in rows:
        mark = f'<i class="ghost" style="left:{100 * ghost / top:.1f}%"></i>' if ghost is not None and look else ""
        out.append(f'<div class="bar-row"><span class="bar-name">{esc(name)}</span><span class="bar-track"><i class="bar{" look" if look else ""}" style="width:{100 * value / top:.1f}%"></i>{mark}</span>'
                   f'<span class="bar-val">{esc(text)}</span></div>')
    return "".join(out)


def cost_figure(data: dict) -> str:
    cards = data["cards"]
    minutes = bar_rows([(c["name"], c["minutes"], f"{c['minutes']:.1f} min", c["id"] == "h200") for c in cards])
    su = bar_rows([(c["name"], c["su"], f"{c['su']:.2f} SU", c["id"] == "h200") for c in cards], ghost=data["h200_other_su"])
    return (f'<div class="pair"><div class="bars"><p class="bars-title">Minutes of training</p>{minutes}</div>'
            f'<div class="bars"><p class="bars-title">Allocation used, SU</p>{su}</div></div>')


def finals_chart(data: dict, wide: bool) -> str:
    """The loss after the last step of every run on one short axis, one row a run."""
    finals = data["finals"]
    W = 720 if wide else 360
    L, R, T, row = (150, 70, 34, 30) if wide else (12, 64, 34, 46)
    H = T + row * len(finals) + 40
    values = [f["loss"] for f in finals]
    lo, hi = math.floor(min(values) * 1000 - 0.5) / 1000, math.ceil(max(values) * 1000 + 0.5) / 1000
    X = lambda v: L + (W - L - R) * (v - lo) / (hi - lo)                                           # noqa: E731
    out = [f'<svg class="chart {"fig-wide" if wide else "fig-narrow"}" viewBox="0 0 {W} {H}" role="img" aria-label="Held-out loss after the last step of {WORDS[len(finals)]} runs">']
    bottom = T + row * len(finals)
    ticks = [lo + i / 1000 for i in range(int(round((hi - lo) * 1000)) + 1)]
    for v in ticks[:: 1 if wide else 2]:
        out.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T}" y2="{bottom}"/><text class="tick" x="{X(v):.1f}" y="{bottom + 18}" text-anchor="middle">{v:.3f}</text>')
    by = {f["id"]: f for f in finals}
    ys = {f["id"]: T + row * i + (row / 2 if wide else row - 14) for i, f in enumerate(finals)}
    pair = sorted([by["a40"]["loss"], by[AGAIN]["loss"]])
    out.append(f'<rect class="band" x="{X(pair[0]):.1f}" y="{ys["a40"] - 11:.1f}" width="{X(pair[1]) - X(pair[0]):.1f}" height="{ys[AGAIN] - ys["a40"] + 22:.1f}"/>')
    a, b = data["between"]
    out.append(f'<path class="bracket" d="M{X(a):.1f},{T - 6} v-6 H{X(b):.1f} v6"/><text class="tick" x="{(X(a) + X(b)) / 2:.1f}" y="{T - 17}" text-anchor="middle">{data["between_text"]} between the cards</text>')
    for f in finals:
        y, x = ys[f["id"]], X(f["loss"])
        if wide:
            out.append(f'<text class="name" x="{L - 14}" y="{y + 4:.1f}" text-anchor="end">{esc(f["name"])}</text>')
        else:
            out.append(f'<text class="name" x="{L}" y="{y - 16:.1f}">{esc(f["name"])}</text>')
        out.append(f'<line class="row" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>')
        look = f["id"] in ("a40", AGAIN)
        out.append(f'<circle class="dot{" look" if look else ""}" cx="{x:.1f}" cy="{y:.1f}" r="5.5"><title>{esc(f["name"])}: {f["loss"]:.5f}</title></circle>')
        out.append(f'<text class="val" x="{W - R + 10}" y="{y + 4:.1f}">{f["loss"]:.5f}</text>')
    out.append("</svg>")
    return "".join(out)


def settings_figure(data: dict) -> str:
    cards, settings = data["cards"], data["settings"]
    radios = "".join(f'<input type="radio" name="grid-card" id="grid-{c["id"]}"{" checked" if i == 0 else ""}><label for="grid-{c["id"]}">{c["name"]}</label>' for i, c in enumerate(cards))
    views = "".join('<div class="view"><div class="bars stacked">' + bar_rows([(s["label"] + (" (the long run's setting)" if s["main"] else ""), s[c["id"]], f"{s[c['id']]:,} tokens a second", s["main"]) for s in settings])
                    + "</div></div>" for c in cards)
    return f'<div class="switch" role="group" aria-label="Card">{radios}<div class="views">{views}</div></div>'


def settings_table(data: dict) -> str:
    head = "<tr><th>Setting</th>" + "".join(f"<th>{c['name']}</th>" for c in data["cards"]) + "</tr>"
    rows = "".join(f"<tr><td>{esc(s['label'])}</td>" + "".join(f"<td>{s[c['id']]:,}</td>" for c in data["cards"]) + "</tr>" for s in data["settings"])
    return f"<table>{head}{rows}</table>"


def precision_figure(data: dict) -> str:
    rows = [(p["name"], p["minutes"], f"{p['minutes']:.1f} min · loss {p['loss']:.5f}", p["id"] == FULL) for p in data["precision"]]
    return f'<div class="bars stacked">{bar_rows(rows)}</div>'


def samples_figure(data: dict) -> str:
    return "".join(f'<div class="sample"><p class="label">{esc(s["name"])}</p><p class="written"><b>{esc(s["opening"])}</b><span class="same">{esc(s["same"])}</span>{esc(s["rest"])} …</p></div>'
                   for s in data["samples"])


def expected_table(rows: list[dict]) -> str:
    head = "<tr><th>What</th><th>Card</th><th>Expected</th><th>Measured</th></tr>"
    body = "".join(f"<tr><td>{esc(r['what'])}</td><td>{esc(r['card'])}</td><td>{esc(r['range'])}</td><td>{'' if r['inside'] else '<b>'}{esc(r['value'])}{'' if r['inside'] else '</b>'}</td></tr>" for r in rows)
    return f"<table>{head}{body}</table>"


def page(data: dict) -> str:
    fill = {**data["say"],
            "fig_loss": loss_figure(data), "table_loss": loss_table(data), "fig_cost": cost_figure(data),
            "fig_finals": finals_chart(data, True) + finals_chart(data, False),
            "fig_settings": settings_figure(data), "table_settings": settings_table(data), "fig_precision": precision_figure(data),
            "fig_samples": samples_figure(data), "table_misses": expected_table(data["misses"]), "table_expected": expected_table(data["expected"])}
    used = set()

    def put(m: re.Match) -> str:
        used.add(m.group(1))
        return fill[m.group(1)]

    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", put, TEMPLATE.read_text())
    assert used == set(fill), sorted(set(fill) - used)
    first, rest = text.split("\n", 1)
    return first + "\n<!-- Made by scripts/build_train.py from scripts/train_page.html and results/raw_train/. Do not edit. -->\n" + rest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    wanted = page(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != wanted:
            print(f"{OUT.relative_to(ROOT)} is not what the records give: run scripts/build_train.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(wanted)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(wanted):,} characters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
