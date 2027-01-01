"""docs/size.html shows what the size records give, nothing typed in by hand, and says what the records do not show."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from gpubench import compress

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_size"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_size", ROOT / "scripts" / "build_size.py")
build_size = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_size)

RUNS = ("16bit/a40", "16bit/a100", "16bit/h200", "4bit/a40", "4bit/a100")
PART = {"16bit/a40": "A", "16bit/a100": "A", "16bit/h200": "B", "4bit/a40": "C", "4bit/a100": "C"}
MODELS = yaml.safe_load((ROOT / "configs" / "models_size.yaml").read_text())
GB = 2**30 / 1e9


PAGE = (ROOT / "docs" / "size.html").read_text()
TEMPLATE = (ROOT / "scripts" / "size_page.html").read_text()
CSS = (ROOT / "docs" / "assets" / "explain.css").read_text()
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"


def plain(text: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))


BODY = PAGE[PAGE.index("<body>"):]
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


@pytest.fixture(scope="module")
def published() -> dict:
    """The page's data, as the build script takes it from the records."""
    return json.loads(json.dumps(build_size.build()))


@pytest.fixture(scope="module")
def reports() -> dict:
    """run -> the stored report, and run -> model -> its row"""
    whole = {k: json.loads((RAW / k / "report.json").read_text()) for k in RUNS}
    return {"whole": whole, "rows": {k: {v["model"]: v for v in r["variants"]} for k, r in whole.items()}}


def replies(run: str, model: str) -> dict:
    return {r["id"]: r for r in compress.jsonl(RAW / run / f"{model}__vllm" / "quality.jsonl")}


def test_the_page_is_current(published):
    assert PAGE == build_size.page(published), "run scripts/build_size.py"


def test_page_data_is_the_reports(published, reports):
    rows = reports["rows"]
    assert [r["id"] for r in published["runs"]] == list(RUNS) and {r["id"]: r["part"] for r in published["runs"]} == PART
    assert [c["id"] for c in published["cards"]] == ["a40", "a100", "h200"]
    # "five sizes on three cards", as the page's first lines say in words
    assert len({m["label"] for m in published["sizes"]}) == 5 and len(published["sizes"]) == 8 and len(published["cards"]) == 3
    for r in published["runs"]:
        rep = reports["whole"][r["id"]]
        assert r["models"] == [v["model"] for v in rep["variants"]] and r["baseline"] == rep["baseline"] == r["models"][[m.split("-")[1] for m in r["models"]].index("7b")]
        assert float(r["alpha_text"]) == pytest.approx(rep["alpha"], abs=0.0001) and r["card"] == rep["gpu"]
    for m in published["sizes"]:
        got = {rows[k][m["key"]]["weights_gib"] for k in RUNS if m["key"] in rows[k]}
        assert len(got) == 1 and m["weights_gb"] == pytest.approx(got.pop() * GB, abs=0.006)
        assert m["bits"] == MODELS["models"][m["key"]]["bits"] and m["name"] == f"{m['label']}, {m['bits']} bit"
    total = {c["id"]: c["memory_gb"] for c in published["cards"]}
    assert len(published["memory"]) == sum(len(rows[k]) for k in RUNS) == 17
    for m in published["memory"]:
        rep = rows[m["run"]][m["model"]]
        assert (m["room_tokens"], m["long_at_once"]) == (rep["cache_tokens"], rep["long_at_once"])
        assert m["room_gb"] == pytest.approx(rep["cache_gib"] * GB, abs=0.006)
        # the three parts of a bar are the whole card, and none is negative
        assert m["weights_gb"] + m["room_gb"] + m["rest_gb"] == pytest.approx(total[m["card"]], abs=0.02) and m["rest_gb"] > 0
    # the one size that no small card holds: its weights alone are more than the card has
    big = next(m for m in published["sizes"] if m["key"] == "qwen2.5-32b")
    assert [(x["card"], x["model"]) for x in published["no_fit"]] == [("a40", "qwen2.5-32b"), ("a100", "qwen2.5-32b")]
    assert all(big["weights_gb"] > total[x["card"]] for x in published["no_fit"]) and big["on"] == ["H200"]
    assert list(published["not_run"]) == ["h200"]
    assert len(published["speed"]) == 17 * 7 and len(published["loads"]) == 7
    for s in published["speed"]:
        cell = rows[s["run"]][s["model"]]["cells"][s["load"]]
        assert s["tok_s"] == pytest.approx(cell["tok_s"], abs=0.06) and s["busy"] == cell["card_busy"]
        if s["model"] == reports["whole"][s["run"]]["baseline"]:
            assert s["ratio"] is None and s["ratio_text"] is None
        else:
            axis = published["axes"]["larger" if s["ratio"] < 1 else "smaller"]
            assert s["ratio"] == pytest.approx(cell["ratio"], abs=0.001) and s["ratio"] <= axis["max"]
        assert s["full"] == (s["load"] == "long/16" and rows[s["run"]][s["model"]]["long_at_once"] < 16)
    for a in published["answers"]:
        rep = rows[a["run"]][a["model"]]
        assert (a["right"], a["no_letter"], a["right_again"]) == (rep["right"], rep["no_letter"], rep["changed_by_itself"]["correct_after"])
        assert a["right"] + a["no_letter"] + a["wrong_letter"] == published["family"]["questions"] == 450 == published["answers_axis"]["max"]
    steps = [(k, s) for k in RUNS for s in reports["whole"][k]["steps"]]
    assert len(published["steps"]) == len(steps) == 12
    for got, (k, s) in zip(published["steps"], steps):
        assert (got["run"], got["from"], got["to"], got["lost"], got["gained"], got["seen"]) == (k, s["from"], s["to"], s["lost"], s["gained"], s["seen"])
        assert (got["before"], got["after"], got["net"]) == (s["correct_before"], s["correct_after"], s["net_gained"])
        assert float(got["high_text"]) == pytest.approx(100 * s["interval"][1], abs=0.05) and float(got["would_show_text"]) == pytest.approx(100 * s["would_show"], abs=0.05)
        assert got["seen"] == (s["p"] < float(got["alpha_text"]) + 0.0001 and float(got["low_text"]) > 0)
    expected = [(k, v["model"], e) for k in RUNS for v in reports["whole"][k]["variants"] for e in v["expected"]]
    assert len(published["expected"]) == len(expected) == 77
    for got, (k, m, e) in zip(published["expected"], expected):
        assert (got["run"], got["model"]) == (k, m) and (got["verdict"] == "as expected") == e["as_expected"]


def test_what_the_page_says_in_words(published, reports):
    say, rows = published["say"], reports["rows"]
    short = [c for c in rows["16bit/a40"]["qwen2.5-7b"]["cells"] if c.startswith("short")]
    # about half, about a quarter
    half = [rows[k][m]["cells"][c]["ratio"] for k in RUNS for m in rows[k] if "14b" in m for c in short]
    assert say["half_text"] == f"{min(half):.2f} to {max(half):.2f}" and 0.4 < min(half) and max(half) < 0.6
    quarter = [x["ratio"] for x in rows["16bit/h200"]["qwen2.5-32b"]["cells"].values()] + [rows[k]["qwen2.5-32b-gptq-int4"]["cells"][c]["ratio"] for k in RUNS[3:] for c in short]
    assert say["quarter_text"] == f"{min(quarter):.2f} to {max(quarter):.2f}" and 0.2 < min(quarter) and max(quarter) < 0.33
    # the small sizes are faster, and less so on the faster card
    for card, k in (("A40", "16bit/a40"), ("A100", "16bit/a100")):
        fast = [x["ratio"] for x in rows[k]["qwen2.5-0.5b"]["cells"].values()]
        assert say["tiny_fast"][card] == f"{min(fast):.1f} to {max(fast):.1f}" and max(fast) < float(say["tiny_fewer_text"])    # "not by as much as they are smaller"
    assert float(say["tiny_fast"]["A100"].split(" to ")[1]) < float(say["tiny_fast"]["A40"].split(" to ")[0])
    assert [(x["card"], x["load"]) for x in say["idle"]] == [("A100", "short/32"), ("A100", "short/64")]
    assert all(int(x["busy_text"]) < published["plan"]["busy_below"] for x in say["idle"])
    # which card holds which size
    assert say["mid_long"] == {"A40": 8, "A100": 4, "H200": 80} and say["big4_long"] == {"A40": 12, "A100": 9} and (say["big_long"], say["big_worked_out"]) == (38, 39)
    assert [(x["card"], x["model"], x["holds"]) for x in say["full"]] == [("A40", "14B, 16 bit", 8), ("A100", "14B, 16 bit", 4), ("A40", "32B, 4 bit", 12), ("A100", "32B, 4 bit", 9)]
    # 7B to 14B: not seen on any card, in either kind of weights; 14B to 32B: seen each time, on the H200 only just
    mid = [s for s in published["steps"] if (s["from"].split("-")[1], s["to"].split("-")[1]) == ("7b", "14b")]
    top = [s for s in published["steps"] if (s["from"].split("-")[1], s["to"].split("-")[1]) == ("14b", "32b")]
    assert len(mid) == 5 and not any(s["seen"] for s in mid) and len(top) == 3 and all(s["seen"] for s in top)
    assert all(s["net"] > 0 and float(s["low_text"]) < 0 < float(s["high_text"]) for s in mid)       # "no difference seen", not "no difference"
    assert say["would_show_text"] == f"{min(float(s['would_show_text']) for s in mid):.1f} to {max(float(s['would_show_text']) for s in mid):.1f}"
    assert float(say["not_excluded_text"]) == max(float(s["high_text"]) for s in mid)
    b = next(s for s in top if s["part"] == "B")
    assert (say["b_p_text"], say["b_alpha_text"]) == (b["p_text"], "0.025") == ("0.017", "0.025") and 0.01 < b["p"] < 0.025
    assert [(l["from"].split("-")[1], l["to"].split("-")[1], l["bits"], l["seen"]) for l in published["ladder"]] == \
        [("0.5b", "1.5b", 16, True), ("1.5b", "7b", 16, True), ("7b", "14b", 16, False), ("14b", "32b", 16, True), ("7b", "14b", 4, False), ("14b", "32b", 4, True)]
    # every range that was missed, and which
    missed = [e for e in published["expected"] if e["verdict"] != "as expected"]
    assert say["expected_held"] == 73 == say["expected_all"] - len(missed)
    assert [(e["card"], e["model"], e["kind"], e["verdict"]) for e in missed] == [
        ("A40", "qwen2.5-0.5b", "speed", "above the range"), ("A40", "qwen2.5-1.5b", "right", "above the range"),
        ("A100", "qwen2.5-0.5b", "speed", "above the range"), ("A100", "qwen2.5-1.5b", "right", "above the range")]
    assert [x["label"] for x in say["left_out"]] == ["3B", "72B"] and all(x["licence"] != say["licence"] for x in say["left_out"])
    assert set(MODELS["left_out"]) == {"qwen2.5-3b", "qwen2.5-72b"} and not list(RAW.rglob("qwen2.5-3b__vllm")) and not list(RAW.rglob("qwen2.5-72b__vllm"))


def test_the_smallest_size_and_the_form_of_the_answer(published):
    """About a quarter of the 0.5B model's replies are not a letter; the page says so in its text, with the counts of the records."""
    assert [x["card"] for x in published["letter"]] == ["A40", "A100"]
    for x, run in zip(published["letter"], RUNS[:2]):
        small, larger = replies(run, "qwen2.5-0.5b"), replies(run, "qwen2.5-1.5b")
        none = [i for i, r in small.items() if r["predicted"] is None]
        assert x["no_letter"] == len(none) and x["letters"] == 450 - len(none) and 0.2 < len(none) / 450 < 0.3
        assert all(r["completion_tokens"] == published["plan"]["reply_tokens"] for r in small.values() if r["predicted"] is None)     # cut off at the limit
        assert not any(small[i]["correct"] for i in none) and x["right"] == sum(bool(r["correct"]) for r in small.values())
        gained = [i for i in small if not small[i]["correct"] and larger[i]["correct"]]
        assert (x["gained"], x["gained_no_letter"]) == (len(gained), sum(small[i]["predicted"] is None for i in gained))
    assert all(a["no_letter"] == 0 for a in published["answers"] if a["model"] != "qwen2.5-0.5b")
    # a section of its own, with a figure, right after the right answers
    assert BODY.index('<section id="answers"') < BODY.index('<section id="letter"') < BODY.index('<section id="across"')
    assert "The smallest model often did not answer in the form asked" in FLOW_TEXT and "partly a step in following an instruction" in FLOW_TEXT


def test_what_is_set_side_by_side_outside_the_plan(published):
    """16 bits against 4 bits was never measured in one job: the page says so and counts from the records."""
    same = [x for x in published["across"] if x["kind"] == "same card"]
    other = [x for x in published["across"] if x["kind"] == "other card"]
    assert [(x["card_a"], x["card_b"]) for x in same] == [("A40", "A40"), ("A100", "A100")] and [(x["card_a"], x["card_b"]) for x in other] == [("A40", "H200"), ("A100", "H200")]
    for x, card in zip(same, ("a40", "a100")):
        a, b = replies(f"16bit/{card}", "qwen2.5-14b"), replies(f"4bit/{card}", "qwen2.5-32b-gptq-int4")
        assert (x["right_a"], x["right_b"]) == (sum(bool(r["correct"]) for r in a.values()), sum(bool(r["correct"]) for r in b.values())) == (400, 418)
        assert (x["only_a"], x["only_b"]) == (sum(bool(a[i]["correct"]) and not b[i]["correct"] for i in a), sum(bool(b[i]["correct"]) and not a[i]["correct"] for i in a))
        assert x["seen"] and x["long_b"] > x["long_a"]
    for x, card in zip(other, ("a40", "a100")):
        a, b = replies(f"4bit/{card}", "qwen2.5-32b-gptq-int4"), replies("16bit/h200", "qwen2.5-32b")
        assert (x["right_a"], x["right_b"]) == (sum(bool(r["correct"]) for r in a.values()), sum(bool(r["correct"]) for r in b.values())) == (418, 414)
        assert (x["only_a"], x["only_b"]) == (6, 2) and not x["seen"] and x["p_text"] == "0.289" and "alone_text" not in x     # speed and room are not compared across cards
    assert "The plan did not make these comparisons, and none was made inside one job" in FLOW_TEXT and "only for reference" in FLOW_TEXT
    assert "a pointer, not a result" in FLOW_TEXT and "Numbers from different comparisons are set side by side only where the page says so" in FOLDED


def test_the_7b_model_on_the_h200_against_the_earlier_run(published, reports):
    say = published["say"]
    old: dict[str, list[float]] = {}
    for r in compress.jsonl(ROOT / "results" / "raw" / "h200" / "qwen2.5-7b__vllm" / "repeats.jsonl"):
        old.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
    gaps = [100 * (1 - s["tok_s"] / (sum(old[c]) / len(old[c]))) for c, s in reports["rows"]["16bit/h200"]["qwen2.5-7b"]["cells"].items()]
    assert say["h200_gap_exact_text"] == f"{min(gaps):.1f} to {max(gaps):.1f}" and say["h200_gap_text"] == "1 to 6" and min(gaps) > 1
    assert say["h200_driver"] != say["h200_earlier_driver"]
    assert f"wrote {say['h200_gap_exact_text']} % more slowly on the H200" in FLOW_TEXT and f"({say['h200_driver']} now, {say['h200_earlier_driver']} then)" in FLOW_TEXT
    assert "the records do not say what the cause is" in FLOW_TEXT and "should not be mixed" in FLOW_TEXT


def test_the_page_has_no_numbers_of_its_own(published):
    # the words: no figure typed in, only the names of the cards and of the two ways of storing a weight
    body = re.sub(r"<head>.*?</head>", "", TEMPLATE, flags=re.S)
    assert set(re.findall(r"\{\{([a-z0-9_]+)\}\}", body)) and "{{" not in PAGE
    words = plain(re.sub(r"\{\{[a-z0-9_]+\}\}", " ", body))
    words = re.sub(r"\b(A40|A100|H200|(16|4)(-bit| bits)?)(?![\w-])", " ", words)
    assert not re.search(r"\d", words), re.findall(r"\S*\d\S*", words)
    assert "counter(section, decimal-leading-zero)" in CSS and '"Fig. " counter(figure)' in CSS
    # the page: every number in its text is a number of the data
    known = set()
    for v in leaves(published):
        if isinstance(v, str):
            known.update(re.findall(NUMBER, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            known.add(str(v))
    known.update({"16", "4"})                                                                     # the two ways of storing a weight
    printed = set(re.findall(NUMBER, TEXT))
    assert printed - known == set(), sorted(printed - known)
    assert len(printed) > 300
    # a count written as a word is the count
    say = build_size.picked(published)["say"]
    assert (say["n_sizes"], say["n_cards"], say["n_misses"], say["rounds"]) == ("five", "three", "four", "two")
    assert len({x["label"] for x in published["sizes"]}) == 5 and len(published["cards"]) == 3 and published["plan"]["rounds"] == 2


def test_each_result_stands_on_the_page(published):
    """Read back out of the page, result by result, and set against the data."""
    size = {x["key"]: x for x in published["sizes"]}
    run = {r["id"]: r for r in published["runs"]}
    card = {c["id"]: c["short"] for c in published["cards"]}
    rows = lambda summary: re.findall(r"<tr>(.*?)</tr>", BODY[BODY.index(summary):].split("</details>")[0], flags=re.S)[1:]      # noqa: E731
    cells = lambda row: [plain(re.sub(r"</?b>", "", c)).strip() for c in re.findall(r"<td>(.*?)</td>", row, flags=re.S)]                              # noqa: E731
    # every step between two sizes, on every card
    steps = [cells(r) for r in rows("Every step on every card")]
    assert len(steps) == len(published["steps"]) == 12
    for got, x in zip(steps, published["steps"]):
        said = "a gain" if x["seen"] else "no difference seen"
        assert got == [f"{x['part']} · {card[run[x['run']]['card']]}", f"{size[x['from']]['label']} to {size[x['to']]['label']}, {run[x['run']]['bits']} bit",
                       f"{x['before']}, {x['after']}", f"{x['lost']}, {x['gained']}", f"{x['points_text']} ({x['low_text']} to {x['high_text']}): {said}",
                       f"{x['p_text']} ({x['alpha_text']})", x["would_show_text"]]
    # every range written down before the runs
    ranges = [cells(r) for r in rows("All 77 ranges")]
    assert len(ranges) == len(published["expected"]) == 77
    for got, e in zip(ranges, published["expected"]):
        assert got[0].startswith(f"{e['card']}, {size[e['model']]['name']}: ") and got[1:] == [e["range_text"], e["measured_text"]]
    # memory, speed, and the comparisons across jobs
    memory = [cells(r) for r in rows("How memory was measured")]
    assert [m[2:] for m in memory] == [[size[m["model"]]["weights_text"], m["room_text"], f"{m['long_at_once']} ({m['worked_out']})"] for m in published["memory"]]
    speed = [cells(r) for r in rows("How speed was measured")]
    assert len(speed) == len(published["speed"]) == 119
    for got, x in zip(speed, published["speed"]):
        assert got[3].startswith(f"{x['tok_s_text']} tokens a second") and (x["ratio_text"] is None or f"({x['ratio_text']} times)" in got[3])
        assert ("card full" in got[3]) == x["full"] and ("card busy" in got[3]) == (not x["busy"])
    across = [cells(r) for r in rows("The four comparisons")]
    assert [a[2] for a in across] == [f"{x['right_a']}, {x['right_b']}" for x in published["across"]]
    assert [a[3].split(":")[0] for a in across] == [f"{x['only_a']}, {x['only_b']}; {x['p_text']}" for x in published["across"]]
    # the figures: right answers of every size in every job, and the long conversations that fit
    for a in published["answers"]:
        assert f'<span class="bar-val">{a["right"]} right</span>' in BODY
    for m in published["memory"]:
        assert f'<span class="bar-val">{m["long_at_once"]}</span>' in BODY
    for x in published["no_fit"]:
        assert f"does not fit, the model alone takes {x['weights_text']} GB" in BODY


def test_what_the_page_does_not_show_is_said(published):
    """Each limit stands in the text that is read without opening anything, with the numbers of the data."""
    s, a40, a100 = published["say"], *published["letter"]
    # the smallest size often gave no letter
    assert (a40["no_letter"], a100["no_letter"], a40["gained_no_letter"], a40["gained"], a100["gained_no_letter"], a100["gained"]) == (116, 115, 72, 168, 72, 169)
    assert "In 116 and 115 of its 450 replies on the A40 and A100, about a quarter, the 0.5B model began to explain instead" in FLOW_TEXT
    assert "72 of the 168 questions gained on the A40, and 72 of the 169 on the A100, are questions where 0.5B gave no letter" in FLOW_TEXT
    assert "Those count as wrong, as they would for every size" in FLOW_TEXT and "With a longer reply allowed, or another way of asking, its number would be different." in FLOW_TEXT
    # no difference seen from 7B to 14B, on every card, and what that does and does not mean
    between = [x for x in published["steps"] if (x["from"], x["to"]) in {("qwen2.5-7b", "qwen2.5-14b"), ("qwen2.5-7b-gptq-int4", "qwen2.5-14b-gptq-int4")}]
    assert len(between) == 5 and not any(x["seen"] for x in between) and all(x["seen"] for x in published["steps"] if x not in between)
    assert "From 7B to 14B no difference was seen on any card" in FLOW_TEXT and f"up to {s['not_excluded_text']} in a hundred is not ruled out, and neither is no gain" in FLOW_TEXT
    assert FLOW.count("no difference seen from 7B") == 5 and "nothing that 450 questions could show from 7B to 14B on any card" in FLOW_TEXT
    # the gain from 14B to 32B on the largest card is only just past the mark
    assert f"on the H200 only just: p = {s['b_p_text']}, where {s['b_alpha_text']} was the mark to stay under" in FLOW_TEXT and (s["b_p_text"], s["b_alpha_text"]) == ("0.017", "0.025")
    # fewer bits against a smaller size: not planned, not one job; across cards the answers only, for reference
    assert "The plan did not make these comparisons, and none was made inside one job" in FLOW_TEXT and "a pointer, not a result" in FLOW_TEXT
    assert "Across two cards only the answers can be compared, and only for reference" in FLOW_TEXT and "Set side by side, though not measured together" in FLOW_TEXT
    assert f"gave a different letter to {s['noise_text']} of the 450 questions on another card" in FLOW_TEXT
    # one run on each card
    assert "One family of models, one run on each card." in FLOW_TEXT and "Each card was measured once." in FLOW_TEXT
    # the 7B model on the largest card was slower than in the earlier run, and nobody knows why
    assert f"The 7B model wrote {s['h200_gap_exact_text']} % more slowly on the H200" in FLOW_TEXT and s["h200_gap_exact_text"] == "1.1 to 6.1"
    assert "the records do not say what the cause is" in FLOW_TEXT and "these speeds should not be mixed with the earlier ones" in FLOW_TEXT
    # what was expected: 73 of 77, and the four that did not hold are shown
    assert f"{s['expected_held']} of {s['expected_all']} held" in FLOW_TEXT and (s["expected_held"], s["expected_all"]) == (73, 77)
    misses = [e for e in published["expected"] if e["verdict"] != "as expected"]
    assert len(misses) == 4 and all(f"<b>{e['measured_text']}</b>" in FLOW for e in misses) and FLOW.count("<table") == 1
    # and the smaller ones
    for words in ("the measurements fit that and do not test it", "Written answers were not judged", "Another family can gain more or less",
                  "measures a card with a queue in front of it", "3B and 72B", "nothing here says what a larger model costs in rent",
                  "was measured for the middle size only", "but only just"):
        assert words in FLOW_TEXT, words
    # moved into folded blocks, not dropped
    for words in ("busy 67 % of the time", "busy 84 % of the time", "one too high for 14B, 16 bit on the A40", "the figure and the table use the first round",
                  "The smaller sizes were measured with 16-bit weights only", "in the cases where the card was the limit for both sizes",
                  "within 4.4 % of each other", "Not run on the H200", "Speed and room belong to a card"):
        assert words in FOLDED, words


def test_the_page_follows_the_plain_layout():
    # no script, and the browser asks nobody but this site for anything
    assert "<script" not in PAGE and "javascript:" not in PAGE and " on" + "click=" not in PAGE
    assert re.findall(r'<link[^>]+href="([^"]+)"', PAGE) == ["assets/explain.css"] and not re.search(r"<(img|iframe|video|audio|object|embed|source|svg)\b", PAGE)
    assert "url(" not in CSS and "@import" not in CSS and "http" not in CSS and "box-shadow" not in CSS
    assert "site.css" not in PAGE and not (ROOT / "docs" / "assets" / "size.js").exists() and not (ROOT / "docs" / "data" / "size-data.js").exists()
    # the four switches are radio buttons, and the stylesheet shows as many views as the longest switch has
    groups = {}
    for name in re.findall(r'<input type="radio" name="([a-z]+)"', PAGE):
        groups[name] = groups.get(name, 0) + 1
    assert groups == {"cost": 5, "fit": 3, "right": 5, "across": 2} and PAGE.count(" checked>") == 4
    assert all(f".switch input:nth-of-type({n}):checked ~ .views .view:nth-child({n})" in CSS for n in range(1, 6))
    # in what is read without opening anything: one figure a section, one table, and none wider than four columns
    assert FLOW.count("<figure>") == FLOW.count("<figcaption>") == 6 and BODY.count('<p class="num"></p>') == 7
    for table in re.findall(r"<table.*?</table>", FLOW, flags=re.S):
        assert max(row.count("<th>") + row.count("<td>") for row in table.split("<tr>")[1:]) <= 4
    for section in re.findall(r"<section id=.*?</section>", FLOW, flags=re.S):
        assert len(re.findall(r"<p>", section)) <= 3, section[:60]
    # 1,200 to 1,500 words to read, the marks of the figures aside
    prose = plain(re.sub(r"<figure>.*?</figure>|<details>.*?</details>", " ", BODY, flags=re.S))
    captions = plain(" ".join(re.findall(r"<figcaption>.*?</figcaption>", FLOW, flags=re.S)))
    assert 1200 <= len(prose.split()) + len(captions.split()) <= 1500, len(prose.split()) + len(captions.split())
    # the short answer and the plain words come before the first figure; headings say the finding
    assert PAGE.index('class="answer"') < PAGE.index("In plain words") < PAGE.index("<figure>")
    for heading in ("Twice the size, twice the memory, half the speed", "The largest size fits only on the largest card", "A step up does not always show in the answers",
                    "The smallest model often did not answer in the form asked", "Fewer bits answered better than a smaller size: a pointer, not a result",
                    "Most of what was expected held", "What this does not show"):
        assert f">{heading}</h2>" in PAGE


def test_the_site_links_to_the_page():
    index = (ROOT / "docs" / "index.html").read_text()
    assert 'href="size.html"' in index and 'href="size.html"' in (ROOT / "docs" / "compress.html").read_text()
    for target in ("index.html", "compress.html", "capacity.html"):
        assert f'href="{target}"' in PAGE and (ROOT / "docs" / target).exists()
    assert "blob/main/results/raw_size/README.md" in PAGE and "blob/main/docs/PLAN_SIZE.md" in PAGE and (ROOT / "docs" / "PLAN_SIZE.md").exists()
    # the trial page is gone, and nothing names it
    assert not (ROOT / "docs" / "size-plain.html").exists() and "Trial layout" not in PAGE and "noindex" not in PAGE
    for name in ("docs/index.html", "docs/ROADMAP.md", "docs/REPORT.md", "README.md"):
        assert "size-plain" not in (ROOT / name).read_text(), name
    # nothing that names a person, an account or a place on the cluster
    for text in (PAGE, TEMPLATE, (ROOT / "scripts" / "build_size.py").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|/Us" + "ers/", text)
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B4 |"))
    assert "size.html" in row and "no page yet" not in row
    assert "python scripts/build_size.py" in (ROOT / "docs" / "REPORT.md").read_text()
