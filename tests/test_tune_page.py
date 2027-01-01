"""docs/tune.html shows what the fine-tuning records give, nothing typed in by hand, and says what was not measured."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_finetune"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_tune", ROOT / "scripts" / "build_tune.py")
build_tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_tune)

CARDS, METHODS = ("a40", "a100", "h200"), ("lora", "qlora", "full")


PAGE = (ROOT / "docs" / "tune.html").read_text()
TEMPLATE = (ROOT / "scripts" / "tune_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
CARD_NAMES = r"\b(A40|A100|H200|(16|8|4)(-bit| bits)?)(?![\w-])"          # the only figures the words may hold: names


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = re.sub(r"<script[^>]*>.*?</script>", " ", PAGE[PAGE.index("<body>"):], flags=re.S)
FLOW = re.sub(r"<details>.*?</details>", " ", BODY, flags=re.S)      # what is read without opening anything
FOLDED = plain(" ".join(re.findall(r"<details>.*?</details>", BODY, flags=re.S)))
TEXT, FLOW_TEXT = plain(BODY), plain(FLOW)


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    else:
        yield x


def numbers_of(data: dict) -> set[str]:
    known = set()
    for v in leaves(data):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    return known


def folded_rows(summary: str) -> list[list[str]]:
    """The rows of the table in the folded block with this heading, as plain text."""
    block = BODY[BODY.index(summary):].split("</details>")[0]
    return [[plain(re.sub(r"</?b>", "", c)).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)] for row in re.findall(r"<tr>(.*?)</tr>", block, flags=re.S)[1:]]


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_tune.build()))


@pytest.fixture(scope="module")
def records() -> dict:
    """(card, method, batch, tokens per text) -> the recorded cell"""
    out = {}
    for card in CARDS:
        for method in METHODS:
            for line in (RAW / card / f"qwen2.5-7b__{method}" / "cells.jsonl").read_text().splitlines():
                c = json.loads(line)
                out[(card, method, c["batch"], c["seq_len"])] = c
    return out


def test_the_page_is_current(published):
    assert PAGE == build_tune.page(published), "run scripts/build_tune.py"


def test_recorded_runs_are_complete(records):
    """What the page and the README say about the three runs."""
    assert len(records) == 3 * 3 * 6 and {c["status"] for c in records.values()} == {"ok", "oom"}
    for card in CARDS:
        assert (RAW / card / "COMPLETE").exists()
        for method in METHODS:
            stage = json.loads((RAW / card / f"qwen2.5-7b__{method}" / "stage.json").read_text())
            assert stage["status"] == "ok" and stage["allocated_before_mib"] <= 64      # each stage began on an empty card
    ok = [c for c in records.values() if c["status"] == "ok"]
    assert all(c["timed_steps"] == 20 and c["warmup_steps"] == 3 and c["step_s_min"] > 0 for c in ok)
    # full fine-tuning ran only on the largest card, and the largest cell ran nowhere
    assert {k[0] for k, c in records.items() if k[1] == "full" and c["status"] == "ok"} == {"h200"}
    assert all(c["status"] == "oom" for k, c in records.items() if k[2] * k[3] == 16 * 2048)
    # a step with the same number of tokens fits or does not fit, whichever way it is cut into texts
    for card in CARDS:
        for method in METHODS:
            for a, b in (((4, 512), (1, 2048)), ((16, 512), (4, 2048))):
                assert records[(card, method, *a)]["status"] == records[(card, method, *b)]["status"]


def test_page_data_is_the_records(published, records):
    say = published["say"]
    assert say["combinations"] == len(records) and say["ran"] == sum(c["status"] == "ok" for c in records.values())
    assert [c["id"] for c in published["cards"]] == list(CARDS) and [m["key"] for m in published["methods"]] == list(METHODS)
    memory = {c["id"]: c["memory_gb"] for c in published["cards"]}
    for m in published["methods"]:
        assert len(m["speed"]) == 3 * 6 and "{" not in m["what"]
        for s in m["speed"]:
            rec = records[(s["card"], m["key"], s["batch"], s["seq_len"])]
            assert s["ok"] == (rec["status"] == "ok")
            if s["ok"]:
                assert s["tok_s"] == pytest.approx(rec["train_tok_s"], abs=0.06)
                assert s["tok_s"] == pytest.approx(s["tokens"] / rec["step_s_median"], rel=1e-3)     # tokens in a step over the median step
                assert s["tok_s"] <= published["speed_axis"]["max"]
            else:
                assert s["tok_s"] is None and s["tok_s_text"] is None      # not measured stays not measured
        for n in m["need"]:
            mine = [c for k, c in records.items() if k[1] == m["key"] and k[2] * k[3] == n["tokens"]]
            assert sorted(n["fits"]) == sorted({c["gpu"] for c in mine if c["status"] == "ok"})
            if n["peak_gb"] is None:
                assert not n["fits"] and n["fits_text"] == "did not fit on any card"
                continue
            assert n["peak_spread_gb"] < 0.1                                # the same step needs the same memory on every card
            assert n["peak_gb"] == pytest.approx(max(c["torch_peak_allocated_mib"] for c in mine if c["status"] == "ok") * 2**20 / 1e9, abs=0.01)
            # the chart's reading rule holds: the bar ends before the line of every card that ran it, and beyond the others
            assert all((n["peak_gb"] < memory[card]) == (card in n["fits"]) for card in CARDS)
            assert n["peak_gb"] <= published["memory_axis"]["max"]
    assert all(c["memory_gb"] <= published["memory_axis"]["max"] for c in published["cards"])
    assert published["speed_default"] in published["speed_sizes"]


def test_what_the_page_says_in_words(published, records):
    say = published["say"]
    assert say["full_cards"] == ["H200"] and say["fast"] == "H200" and say["slow"] == "A40"
    rate = lambda card: records[(card, "lora", published["speed_default"] // 512, 512)]["train_tok_s"]  # noqa: E731
    assert float(say["fast_over_slow_text"]) == pytest.approx(rate("h200") / rate("a40"), abs=0.05)
    ratios = [records[(k[0], "qlora", k[2], k[3])]["train_tok_s"] / c["train_tok_s"] for k, c in records.items()
              if k[1] == "lora" and c["status"] == "ok" and records[(k[0], "qlora", k[2], k[3])]["status"] == "ok"]
    assert int(say["qlora_low_text"]) == round(100 * min(ratios)) and int(say["qlora_high_text"]) == round(100 * max(ratios))
    assert max(ratios) < 1                                                   # "costs speed on every card"
    full = [c for k, c in records.items() if k[1] == "full" and c["status"] == "ok"]
    assert say["full_cells"] == len(full) and say["full_ended_higher"] == sum(c["loss_last"] > c["loss_first"] for c in full)
    assert float(say["full_first_loss_text"]) > 2 * float(say["lora_first_loss_text"])   # the page calls these settings unfit for training


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in, only the names of the cards and of the ways of storing a number
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = re.sub(CARD_NAMES, " ", plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body)))
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    # the page: every number in its text is a number of the data
    printed = set(re.findall(NUMBER, re.sub(r"\b(A40|A100|H200)\b", " ", TEXT)))
    assert printed - numbers_of(published) == set(), sorted(printed - numbers_of(published))
    assert len(printed) > 50
    say = build_tune.picked(published)["say"]
    assert (say["n_cards"], say["n_ways"]) == ("three", "three") and len(published["cards"]) == len(published["methods"]) == 3


def test_each_result_stands_on_the_page(published):
    """Read back out of the page, result by result, and set against the data."""
    cards = published["cards"]
    memory = folded_rows("How memory was measured")
    assert memory == [[m["name"], f"{n['tokens_text']} ({', '.join(n['shapes'])})", n["peak_text"] or "not measured", n["fits_text"]] for m in published["methods"] for n in m["need"]]
    speed = folded_rows("How speed was measured")
    assert len(speed) == 3 * 6
    for m in published["methods"]:
        for sh in [x for x in m["speed"] if x["card"] == cards[0]["id"]]:
            cells = [next(x for x in m["speed"] if x["card"] == c["id"] and x["shape"] == sh["shape"]) for c in cards]
            ran = [x for x in cells if x["ok"]]
            assert [m["name"], sh["shape"], *[x["tok_s_text"] if x["ok"] else "does not fit" for x in cells], f"{ran[-1]['peak_text']} GB" if ran else "not measured"] in speed
    assert sum("does not fit" in cell for row in speed for cell in row) == published["say"]["combinations"] - published["say"]["ran"]
    # the figures: every step's memory, and every speed of the steps made of the shorter texts
    for m in published["methods"]:
        for n in m["need"]:
            name = f'<span class="bar-name">{n["tokens_text"]} tokens in a step: {n["fits_text"]}</span>'
            assert (f'{name}<span class="bar-track none"></span><span class="bar-val">none</span>' if n["peak_text"] is None else f'<span class="bar-val">{n["peak_text"]} GB</span>') in FLOW
        for x in m["speed"]:
            if x["seq_len"] == published["plan"]["seq"] and x["ok"]:
                assert f'<span class="bar-val">{x["tok_s_text"]}</span>' in FLOW
    # the reading rule of the memory figure: a line for every card, at its own memory, on the figure's scale
    top = published["memory_axis"]["max"]
    for c in cards:
        assert FLOW.count(f'<i class="ref" style="left:{100 * c["memory_gb"] / top:.1f}%"></i>') == sum(n["peak_gb"] is not None for m in published["methods"] for n in m["need"])
    # the accent is for the one thing to look at: the heavy way in the memory figure, the fastest card in the speed figure
    full = next(m for m in published["methods"] if m["all"])
    fast = next(c for c in cards if c["short"] == published["say"]["fast"])
    fast_bars = sum(x["ok"] and x["card"] == fast["id"] and x["seq_len"] == published["plan"]["seq"] for m in published["methods"] for x in m["speed"])
    assert FLOW.count('class="bar look"') == 2 + sum(n["peak_gb"] is not None for n in full["need"]) + fast_bars + 1      # the two slivers, and the error of the heavy way


def test_what_the_page_does_not_show_is_said(published, records):
    """What was not measured stands where it is read without opening anything, with the numbers of the data."""
    say = published["say"]
    answer = plain(re.search(r'<aside class="answer".*?</aside>', PAGE, flags=re.S).group())
    # the three things that must stay prominent: only the cost of a step, one run a card, no comparison with serving
    assert "Only the cost of a step was measured, once on each card: not whether the model got better, and not how training compares with answering questions." in answer
    assert ">Only the cost of a step was measured, not whether the model learned</h2>" in PAGE
    for words in ("Whether the model learns anything. Only the cost of a step was measured.", "Each card was measured once. There is no repeat",
                  "No comparison with answering questions.", "their speeds are not set side by side here",
                  "A handful of steps on plain text cannot show that a model got better at a job, and nothing here claims it.",
                  "The settings used for full fine-tuning would not train a model well.",
                  f"the model's error stood at {say['full_first_loss_text']}, where LoRA on the same text had {say['lora_first_loss_text']}",
                  f"in {say['full_ended_higher']} of its {say['full_cells']} combinations the error was higher at the end than at the start",
                  "It is probably too large when every number is corrected; that was not checked.", "The time and the memory are still what such a step costs.",
                  "A first attempt on one card was set aside", "it is kept in the records and marked", "One model, one set of settings.",
                  "no memory-saving options were used", "This project has no hourly price for these cards",
                  "A step that does not fit cannot be made slower instead. It does not run at all.", "Why was not looked into.",
                  f"A step of {say['nowhere_text']} tokens ran out of memory on every card, in all three ways.",
                  "usually make better use of the card"):
        assert words in FLOW_TEXT, words
    for words in ("the card needs a little more for the software around it", "A card's memory is what its driver reports",
                  "it differs a little from the round number in the card's name", f"{say['ran']} of the {say['combinations']} combinations ran; the others ran out of memory",
                  "divided by the time of the middle one of the 20 timed steps", "ran 3 steps to warm up and then 20 that were timed"):
        assert words in FOLDED, words
    # the sentences that the page adds to the old one hold in the records
    rate = lambda card, texts: records[(card, "lora", texts, 512)]["train_tok_s"]      # noqa: E731
    assert f"LoRA trained {rate('h200', 1):,.0f} tokens a second with a single text in a step and {rate('h200', 16):,.0f} with 16" in FLOW_TEXT
    assert f"the card reported itself busy only {records[('h200', 'lora', 1, 512)]['gpu_util_mean']:.0f} % of the time" in FLOW_TEXT
    assert f"The A40 gained less, from {rate('a40', 1):,.0f} to {rate('a40', 4):,.0f} with the largest step it held." in FLOW_TEXT and records[("a40", "lora", 16, 512)]["status"] == "oom"
    peaks = {}
    for (card, method, b, n), c in records.items():
        if c["status"] == "ok":
            peaks.setdefault((method, b * n), []).append(c["torch_peak_allocated_mib"] * 2**20 / 1e9)
    assert f"it was within {round(max(max(v) - min(v) for v in peaks.values()), 2)} GB on every card that ran it" in FOLDED
    gb = lambda method, tokens: f"{max(peaks[(method, tokens)]):.1f}"                 # noqa: E731
    assert f"{gb('qlora', 512)} GB against {gb('lora', 512)}, and {gb('qlora', 2048)} against {gb('lora', 2048)}" in FLOW_TEXT
    assert f"needed more, {gb('qlora', 8192)} GB against {gb('lora', 8192)}" in FLOW_TEXT


def test_the_page_follows_the_plain_layout():
    # no script, and the browser asks nobody but this site for anything
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source|svg)\b", PAGE)
    assert "site.css" not in PAGE and not (ROOT / "docs" / "assets" / "tune.js").exists() and not (ROOT / "docs" / "data" / "tune-data.js").exists()
    groups = {}
    for name in re.findall(r'<input type="radio" name="([a-z]+)"', PAGE):
        groups[name] = groups.get(name, 0) + 1
    assert groups == {"texts": 3} and PAGE.count(" checked>") == 1
    # in what is read without opening anything: one figure a section, no table, at most three paragraphs
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == 4 and BODY.count('<p class="num"></p>') == 5 and "<table" not in FLOW
    for tab in re.findall(r"<table.*?</table>", BODY, flags=re.S):
        assert ("wide" in tab.split(">")[0]) == (max(row.count("<th>") for row in tab.split("<tr>")[1:]) > 4)
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    captions = plain(" ".join(re.findall(r"<figcaption>.*?</figcaption>", FLOW, flags=re.S)))
    assert 1000 <= len(prose.split()) + len(captions.split()) <= 1500, len(prose.split()) + len(captions.split())
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("Two of the three ways leave the model as it is", "Training every number fits only on the largest card",
                    "The largest card trained several times as fast, and 4-bit storage cost speed on every card",
                    "Only the cost of a step was measured, not whether the model learned", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    assert 'href="tune.html"' in (ROOT / "docs" / "index.html").read_text()
    for target in ("index.html", "train.html", "compress.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/raw_finetune/README.md" in PAGE and "blob/main/docs/PLAN_FINETUNE.md" in PAGE and "blob/main/gpubench/finetune.py" in PAGE
    assert (ROOT / "results" / "raw_finetune" / "README.md").exists() and (ROOT / "docs" / "PLAN_FINETUNE.md").exists() and (ROOT / "gpubench" / "finetune.py").exists()
    assert "python scripts/build_tune.py" in (ROOT / "docs" / "REPORT.md").read_text()
    for text in (PAGE, TEMPLATE, (ROOT / "scripts" / "build_tune.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>", text)
