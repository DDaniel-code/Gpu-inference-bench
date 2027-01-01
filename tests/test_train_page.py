"""docs/train.html is what the train-from-scratch records give: no number typed in by hand, no script, nothing fetched from elsewhere."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest
import yaml

from gpubench import train
from gpubench.gpus import GPUS

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_train"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_train", ROOT / "scripts" / "build_train.py")
build_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_train)

CARDS = ("a40", "a100", "h200")
PLAN = train.load()
PAGE = (ROOT / "docs" / "train.html").read_text()
TEMPLATE = (ROOT / "scripts" / "train_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()


@pytest.fixture(scope="module")
def data() -> dict:
    return build_train.build()


@pytest.fixture(scope="module")
def records() -> dict:
    """What the jobs themselves wrote, read here without the report or the build script."""
    jobs = (*CARDS, "a40-again", "a40-32bit")
    return {"summary": {j: json.loads((RAW / j / "main" / "summary.json").read_text()) for j in jobs},
            "evals": {j: [json.loads(x) for x in (RAW / j / "main" / "evals.jsonl").read_text().splitlines()] for j in jobs},
            "cells": {c: [json.loads(x) for x in (RAW / c / "grid" / "cells.jsonl").read_text().splitlines()] for c in CARDS},
            "report": json.loads((RAW / "report.json").read_text())}


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))


def test_the_page_is_current(data):
    assert PAGE == build_train.page(data), "run scripts/build_train.py"


def test_the_figures_are_the_records(data, records):
    s, ev = records["summary"], records["evals"]
    assert [c["id"] for c in data["cards"]] == list(CARDS)
    for c in data["cards"]:
        r = s[c["id"]]
        assert c["minutes"] == pytest.approx(r["train_s"] / 60) and c["su"] == pytest.approx(r["su"]) and c["loss"] == r["final"]["loss_32bit"]
        assert c["rate"] == PLAN["rates"][r["partition"]] and c["tok_s"] == r["tok_s"]
    # the loss figure: every evaluation of every card, at the step and the minute the run wrote down
    assert len(data["curves"]) == len(ev["a40"]) == PLAN["train"]["steps"] // PLAN["eval"]["every_steps"]
    for i, p in enumerate(data["curves"]):
        for c in CARDS:
            assert (p["step"], p[c]["loss"]) == (ev[c][i]["step"], ev[c][i]["loss"]) and p[c]["minutes"] == pytest.approx(ev[c][i]["train_s"] / 60)
        assert p["tokens_m"] * 1e6 == pytest.approx(p["step"] * PLAN["train"]["batch"] * PLAN["model"]["context"])
    lo, hi = data["loss_axis"]
    assert lo < min(e["loss"] for c in CARDS for e in ev[c]) and hi >= max(e["loss"] for c in CARDS for e in ev[c])
    # every run's last loss, the two A40 runs next to each other
    assert [f["id"] for f in data["finals"]] == ["a40", "a40-again", "a100", "h200", "a40-32bit"]
    assert all(f["loss"] == s[f["id"]]["final"]["loss_32bit"] for f in data["finals"])
    assert data["between"] == [min(s[c]["final"]["loss_32bit"] for c in CARDS), max(s[c]["final"]["loss_32bit"] for c in CARDS)]
    # the timed settings: all six of each card, the long run's own setting marked
    assert len(data["settings"]) == len(PLAN["grid"]["cells"]) == 6 and [x["main"] for x in data["settings"]].count(True) == 1
    for i, x in enumerate(data["settings"]):
        for c in CARDS:
            cell = records["cells"][c][i]
            assert (x["precision"], x["compiled"], x["batch"], x[c]) == (cell["precision"], cell["compiled"], cell["batch"], cell["tok_s"]) and cell["status"] == "ok"
    main = next(x for x in data["settings"] if x["main"])
    assert (main["precision"], main["compiled"], main["batch"]) == (PLAN["train"]["precision"], PLAN["train"]["compile"], PLAN["train"]["batch"])
    assert [p["id"] for p in data["precision"]] == ["a40", "a40-again", "a40-32bit"] and s["a40-32bit"]["precision"] == "32-bit"
    assert all(p["minutes"] == pytest.approx(s[p["id"]]["train_s"] / 60) and p["loss"] == s[p["id"]]["final"]["loss_32bit"] for p in data["precision"])
    # what was expected: every range of the report, and the misses among them
    rep = records["report"]
    assert len(data["expected"]) == rep["ranges"] == 38 and sum(e["inside"] for e in data["expected"]) == rep["inside"] == 33
    assert [(m["id"], m["card"], m["value"]) for m in data["misses"]] == [(m["id"], m["card"].upper(), f"{m['value']:g}") for m in rep["misses"]]
    assert all(m["value"] > m["high"] for m in rep["misses"])                                   # "all came out larger than expected"


def test_what_the_page_says_in_words(data, records):
    s, ev, say = records["summary"], records["evals"], data["say"]
    text = plain(PAGE)
    minutes = [s[c]["train_s"] / 60 for c in CARDS]
    assert say["minutes"] == "23.3, 10.4 and 4.1" == ", ".join(f"{m:.1f}" for m in minutes[:2]) + f" and {minutes[2]:.1f}"
    assert f"Only the time differed: {say['minutes']} minutes." in text and say["n_cards"] == "three" and say["n_runs"] == "five"
    losses = [s[c]["final"]["loss_32bit"] for c in CARDS]
    assert say["loss_cards"] == f"{min(losses):.3f} to {max(losses):.3f}" and f"held-out loss, {say['loss_cards']}." in text
    # the fastest card was not the cheapest, also at the lower rate of its other partition
    su = {c: s[c]["su"] for c in CARDS}
    assert minutes[2] == min(minutes) and su["h200"] == max(su.values()) and float(say["su_h200_over_a40"]) == pytest.approx(su["h200"] / su["a40"], abs=0.05)
    assert s["h200"]["partition"] == "gpuH200x8-interactive" and data["h200_other_su"] == pytest.approx(su["h200"] * PLAN["rates"]["gpuH200x8"] / PLAN["rates"]["gpuH200x8-interactive"])
    assert data["h200_other_su"] > su["a40"] and "still not less than the A40" in text
    assert abs(su["a40"] - su["a100"]) < 0.02 and "those two cost about the same" in text
    # mixed precision against 32-bit on the A40: the same loss in a fraction of the time
    assert float(say["mixed_pct"]) == pytest.approx(100 * s["a40"]["train_s"] / s["a40-32bit"]["train_s"], abs=0.5) and float(say["mixed_pct"]) < 100 / 3
    l32 = {j: s[j]["final"]["loss_32bit"] for j in s}
    assert say["diff_32bit"] == "0.00175 and 0.00112" and abs(l32["a40-32bit"] - l32["a40"]) == pytest.approx(0.00175, abs=1e-6)
    assert max(abs(l32["a40-32bit"] - l32[j]) for j in ("a40", "a40-again")) < float(say["allowed_32bit"]) and "does not say which arithmetic ends lower" in text
    # the same loss after the same text; the level of loss and its minutes
    spread = max(max(ev[c][i]["loss"] for c in CARDS) - min(ev[c][i]["loss"] for c in CARDS) for i in range(len(ev["a40"])))
    assert float(say["eval_spread"]) >= round(spread, 3) and float(say["eval_spread"]) - spread < 0.001
    level = min(PLAN["eval"]["levels"])
    reached = [next(e["train_s"] / 60 for e in ev[c] if e["loss"] <= level) for c in reversed(CARDS)]
    assert say["level"] == f"{level:g}" and say["level_minutes"] == ", ".join(f"{m:.1f}" for m in reached[:2]) + f" and {reached[2]:.1f}" and say["level_cards"] == "H200, A100 and A40"
    # two runs on one card against three cards
    again, between = abs(l32["a40"] - l32["a40-again"]), max(losses) - min(losses)
    assert float(say["again"]) == pytest.approx(again, abs=1e-9) and float(say["between"]) == pytest.approx(between, abs=1e-9)
    assert float(say["between_over_again"]) == pytest.approx(between / again, abs=0.05) and "with one repeat nobody can say whether it is more than chance" in text
    assert between < float(say["allowed_between"]) and again < float(say["allowed_again"])
    # speed ratios of the timed pieces, as the report has them
    exp = {(r["id"], r["card"]): r["value"] for r in records["report"]["expected"]}
    assert say["mixed_x"] == ", ".join(f"{exp[('mixed', c)]:.1f}" for c in CARDS[:2]) + f" and {exp[('mixed', 'h200')]:.1f}"
    assert say["compiled_x"] == f"{min(exp[('compiled', c)] for c in CARDS):.2f} to {max(exp[('compiled', c)] for c in CARDS):.2f}"
    # the model and the text
    assert say["weights_m"] == f"{s['a40']['weights'] / 1e6:.1f}" and say["ln_vocab"] == f"{math.log(PLAN['tokenizer']['vocab']):.2f}"
    assert say["tokens_per_step"] == f"{PLAN['train']['batch'] * PLAN['model']['context']:,}" and say["steps"] == f"{PLAN['train']['steps']:,}"
    tokens = json.loads((RAW / "prepare" / "tokens.json").read_text())["train"]["tokens"]
    assert float(say["pass_pct"]) == pytest.approx(100 * PLAN["train"]["steps"] * PLAN["train"]["batch"] * PLAN["model"]["context"] / tokens, abs=0.5) and float(say["pass_pct"]) < 100
    # the page says what it does not show
    for phrase in ("Each run was done once.", "No score is given to it here", "One run of each kind, one seed.", "Settings that nobody tuned.", "No price in money.", "SU are not money",
                   "was not measured", "The records do not say why"):
        assert phrase in text, phrase


def test_one_loss_for_a_run_and_every_figure_follows_from_what_is_shown(data, records):
    """A run has one final loss on the page, the one evaluated with 32-bit arithmetic, and a reader can redo every difference from the printed numbers."""
    s, say, text = records["summary"], data["say"], plain(PAGE)
    shown = {j: f"{s[j]['final']['loss_32bit']:.5f}" for j in s}
    other = {j: f"{s[j]['final']['loss']:.5f}" for j in s}
    flow = re.sub(r"<details>.*?</details>", "", PAGE, flags=re.S)
    # the folded list of the plan's ranges is the one place with the run's own evaluation, and it says so there
    note = plain(re.search(r'<p class="note">.*?</p>', PAGE, flags=re.S).group(0))
    rep = {(r["id"], r["card"]): r["value"] for r in records["report"]["expected"]}
    assert "as each run evaluated it with its own arithmetic" in note and f"{rep[('between_cards', 'all')]:.5f} between cards and {rep[('again', 'a40')]:.5f} between the two A40 runs" in note
    gaps = [s[j]["final"]["loss"] - s[j]["final"]["loss_32bit"] for j in (*CARDS, "a40-again")]
    assert say["own_higher"] == "0.0002" == f"{min(gaps):.4f}" == f"{max(gaps):.4f}" and f"about {say['own_higher']} higher" in note
    for j in s:
        # printed in the figure of all runs, and again wherever the run is compared; the other evaluation's number is nowhere
        assert PAGE.count(f">{shown[j]}</text>") == 2 and (other[j] == shown[j] or other[j] not in flow)
    for j in ("a40", "a40-again", "a40-32bit"):
        assert f"loss {shown[j]}" in text                                                       # the bars of the 32-bit comparison
    assert f"It ended at a loss of {shown['a40-32bit']}; the two runs with mixed precision at {shown['a40']} and {shown['a40-again']}." in text
    assert "with 32-bit arithmetic, on the whole held-out text" in text and text.count("evaluates every finished model in the same way") == 1
    num = lambda j: float(shown[j])                                                             # noqa: E731
    cards = [num(c) for c in CARDS]
    assert say["between"] == f"{max(cards) - min(cards):.5f}" == "0.00170" and say["again"] == f"{abs(num('a40') - num('a40-again')):.5f}" == "0.00063"
    assert say["between_over_again"] == f"{float(say['between']) / float(say['again']):.1f}" == "2.7"
    assert say["diff_32bit"] == f"{num('a40') - num('a40-32bit'):.5f} and {num('a40-again') - num('a40-32bit'):.5f}"
    every = [num(j) for j in s]
    assert say["spread_pct"] == f"{100 * (max(every) - min(every)) / min(every):.1f}" == "0.2" and say["loss_cards"] == f"{min(cards):.3f} to {max(cards):.3f}" == "1.415 to 1.417"
    assert f"{say['between']} between the cards" in text and f"ended {say['again']} away" in text and f"differ by at most {say['between']}" in text
    # the plan's own limits were written for the run's arithmetic; the page's numbers are inside them as well
    assert float(say["between"]) < float(say["allowed_between"]) and float(say["again"]) < float(say["allowed_again"])
    # the last evaluation against those during a run: more text, a lower loss
    last = records["evals"]["a40"][-1]
    assert say["held_out_all_m"] == f"{s['a40']['final']['held_out_tokens'] / 1e6:.1f}" and say["held_out_m"] == f"{last['held_out_tokens'] / 1e6:.0f}"
    assert all(records["evals"][c][-1]["loss"] > s[c]["final"]["loss_32bit"] for c in CARDS) and "and come out higher" in text


def test_no_number_is_printed_raw(data, records):
    """Every number is rounded for reading, and the card's memory is the card's, not the run's."""
    text = plain(re.sub(r"<title>.*?</title>", " ", PAGE, flags=re.S))
    assert not re.search(r"\d\.\d{6,}", plain(PAGE)), re.findall(r"\S*\d\.\d{6,}\S*", plain(PAGE))
    assert not re.search(r"\d\.\d{6,}", " ".join(map(str, data["say"].values())))
    longest = max(re.findall(r"\d+\.(\d+)", text), key=len)
    assert len(longest) == 5, longest                                                           # losses have five decimals, nothing has more
    say = data["say"]
    # a card's memory is the total its driver reports, in GB of 10^9 bytes: the number in a card's name is a name
    total = {c: json.loads((RAW / c / "env.json").read_text())["gpu"]["memory_total_mib"] * 2**20 / 1e9 for c in CARDS}
    peak = [records["summary"][c]["vram_peak_mib"] * 2**20 / 1e9 for c in CARDS]
    assert say["h200_gb"] == f"{total['h200']:.1f}" == "150.8" and say["h200_gb"] != str(GPUS["h200"]["vram_gb"])
    assert say["peak_gb"] == "11" and all(round(p) == 11 for p in peak) and float(say["h200_gb"]) > 10 * max(peak)
    assert f"The model needed about {say['peak_gb']} GB on every card, and the H200 has {say['h200_gb']} GB." in plain(PAGE)
    assert [c["memory_gb"] for c in data["cards"]] == [pytest.approx(total[c]) for c in CARDS] and all(c["peak_gb"] < c["memory_gb"] for c in data["cards"])


def test_the_samples_are_the_models_own_words(data, records):
    raw = {j: json.loads((RAW / j / "main" / "samples.json").read_text()) for j in ("a40", "h200")}
    pick = build_train.SAMPLE
    assert [x["id"] for x in data["samples"]] == list(pick["jobs"]) == ["a40", "h200"]
    whole = {}
    for x in data["samples"]:
        rec = next(r for r in raw[x["id"]] if (r["opening"], r["way"]) == (pick["opening"], pick["way"]))
        whole[x["id"]] = rec
        assert x["opening"] == rec["opening_text"] and rec["text"].startswith((x["same"] + x["rest"])[:100]) and rec["way"] == "greedy"
        assert f"<b>{build_train.esc(x['opening'])}</b>" in PAGE and build_train.esc(x["rest"]) in PAGE
    a, b = (whole[j]["tokens"] for j in pick["jobs"])
    same = next(i for i, (p, q) in enumerate(zip(a, b)) if p != q)
    assert data["say"]["sample_same"] == build_train.WORDS[same] == "seven" and data["samples"][0]["same"] == data["samples"][1]["same"]
    assert data["samples"][0]["rest"] != data["samples"][1]["rest"]
    agree = {(r["job"], r["opening"], r["way"]): r["same_from_start"] for r in records["report"]["samples"]}
    assert data["say"]["sample_same_again"] == build_train.WORDS[agree[("a40-again", pick["opening"], pick["way"])]]
    # nothing is said about how good the samples are
    assert not re.search(r"\b(fluent|coheren|good stor|well[- ]written|makes sense)", plain(PAGE), flags=re.I)


def test_the_words_have_no_numbers_of_their_own():
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body))
    words = re.sub(r"\b(A40|A100|H200|32-bit|16-bit)(?![\w-])", " ", words)                    # names of cards and of the two kinds of number
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    # section and figure numbers are counted by the stylesheet
    assert "counter(section, decimal-leading-zero)" in CSS and '"Fig. " counter(figure)' in CSS
    assert PAGE.count('<p class="num"></p>') == PAGE.count("<section id=") == 9 and PAGE.count("<figcaption>") == 7


def test_the_page_follows_the_plain_layout():
    # no script, and the browser asks nobody but this site for anything
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source)\b", PAGE)
    assert "url(" not in CSS and "@import" not in CSS and "http" not in CSS and "@font-face" not in CSS
    assert "site.css" not in PAGE                                                               # the other pages keep their own stylesheet
    # large text in a narrow column, system fonts, one accent, light and dark, and a narrow screen
    assert re.search(r"font: 19px/1\.6 var\(--sans\)", CSS) and "max-width: 720px" in CSS
    assert '"Iowan Old Style"' in CSS and "ui-monospace" in CSS and "system-ui" in CSS
    assert CSS.count("--accent:") == 2 and "prefers-color-scheme: dark" in CSS and "@media (max-width: 560px)" in CSS
    assert "box-shadow" not in CSS and not re.search(r"border-radius: (?!0 4px 4px 0)", CSS)
    # both switches are radio buttons; every drawing comes in a wide and a narrow form
    assert PAGE.count('type="radio"') == 2 + len(CARDS) and PAGE.count('class="chart fig-wide"') == PAGE.count('class="chart fig-narrow"') == 3
    # no table wider than four columns, and the long ones are folded away
    for table in re.findall(r"<table>.*?</table>", PAGE, flags=re.S):
        assert max(row.count("<th>") + row.count("<td>") for row in table.split("<tr>")[1:]) <= 4
    flow = re.sub(r"<details>.*?</details>", "", PAGE, flags=re.S)
    assert flow.count("<table>") == 1 and PAGE.count("<details>") == 3
    # about 1,200 to 1,500 words to read, figures and folded tables aside
    prose = plain(re.sub(r"<figure>.*?</figure>|<head>.*?</head>", " ", PAGE, flags=re.S))
    assert 1000 <= len(prose.split()) <= 1500, len(prose.split())
    # headings say the finding; the short answer and the plain words come before the first figure
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("Every card trains the same model", "The fastest card was not the cheapest", "One card does not repeat itself exactly either",
                    "Mixed precision is most of the speed", "The faster arithmetic did not train a worse model"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    assert 'href="train.html"' in (ROOT / "docs" / "index.html").read_text()
    for target in ("index.html", "tune.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/raw_train/README.md" in PAGE and "blob/main/docs/PLAN_TRAIN.md" in PAGE
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B5 |"))
    assert "train.html" in row and "no page yet" not in row
    road = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())
    assert next(x for x in road["stages"] if x["id"] == "train")["status"] == "measured"
    # nothing that names a person, an account or a place on the cluster
    for text in (PAGE, TEMPLATE, CSS, (ROOT / "scripts" / "build_train.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|/Us" + "ers/", text)
