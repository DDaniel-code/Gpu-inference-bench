"""docs/size.html shows what the size records give, nothing typed in by hand."""
from __future__ import annotations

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


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "size-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


@pytest.fixture(scope="module")
def reports() -> dict:
    """run -> the stored report, and run -> model -> its row"""
    whole = {k: json.loads((RAW / k / "report.json").read_text()) for k in RUNS}
    return {"whole": whole, "rows": {k: {v["model"]: v for v in r["variants"]} for k, r in whole.items()}}


def replies(run: str, model: str) -> dict:
    return {r["id"]: r for r in compress.jsonl(RAW / run / f"{model}__vllm" / "quality.jsonl")}


def test_generated_file_is_current():
    assert (ROOT / "docs" / "data" / "size-data.js").read_text() == build_size.text(build_size.build()), "run scripts/build_size.py"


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
    page, script = (ROOT / "docs" / "size.html").read_text(), (ROOT / "docs" / "assets" / "size.js").read_text()
    assert 'class="size-note" id="answers-letter"' in page and page.index('id="answers-letter"') < page.index('id="answers-chart"')   # in the text, above the chart
    assert "did not answer in the form asked for" in script and "partly a step in following an instruction" in script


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
    page = (ROOT / "docs" / "size.html").read_text()
    assert "The plan did not make these comparisons, and none of them was made inside one\n    job." in page and "For reference only" in page
    assert "not as a result" in page and "Three comparisons, kept apart" in page


def test_the_7b_model_on_the_h200_against_the_earlier_run(published, reports):
    say = published["say"]
    old: dict[str, list[float]] = {}
    for r in compress.jsonl(ROOT / "results" / "raw" / "h200" / "qwen2.5-7b__vllm" / "repeats.jsonl"):
        old.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
    gaps = [100 * (1 - s["tok_s"] / (sum(old[c]) / len(old[c]))) for c, s in reports["rows"]["16bit/h200"]["qwen2.5-7b"]["cells"].items()]
    assert say["h200_gap_exact_text"] == f"{min(gaps):.1f} to {max(gaps):.1f}" and say["h200_gap_text"] == "1 to 6" and min(gaps) > 1
    assert say["h200_driver"] != say["h200_earlier_driver"]
    script = (ROOT / "docs" / "assets" / "size.js").read_text()
    assert "the records do not say what the cause is" in script and "should not be mixed" in script


def test_page_has_no_numbers_of_its_own(published):
    page = (ROOT / "docs" / "size.html").read_text()
    script = (ROOT / "docs" / "assets" / "size.js").read_text()
    body = re.sub(r"<head>.*?</head>", "", page, flags=re.S)
    body = re.sub(r'<p class="step">.*?</p>', "", body)                         # the sections' own numbers
    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body))
    assert not re.search(r"\d", plain), "a figure typed into the page"
    quoted = " ".join(re.findall(r'"[^"]*"', script))
    assert not re.search(r"\d+(\.\d+)? ?(GB|GiB|B\b|bit|tokens|times|points|questions|%)", quoted.replace("10^9", "").replace("2^30", "")), "a figure typed into the script"
    assert not re.search(r"\b(A40|A100|H200|L4|L40S)\b", quoted), "a card named in the script and not taken from the data"
    for s in published["speed"]:
        assert s["ratio_text"] is None or f'"{s["ratio_text"]}' not in script
    assert "data/size-data.js" in page and "window.SIZE_DATA" in script
    # the page says what it does not show
    assert "One family of models, one run on each card." in plain
    for phrase in ("Each card was measured once", "One family of models, one serving program", "Only questions with a letter as the answer", "Money"):
        assert phrase in page
    for phrase in ("Small gains", "Two sizes of the family are missing", "The largest card was slower than before", "A full card is not the same measurement",
                   "Wrong beforehand", "Not foreseen", "no difference seen"):
        assert phrase in script
    assert "no difference was seen" in script and '"no difference"' not in script and "does not mean that there is none" in page
    # nothing that names a person, an account or a place on the cluster
    for text in (page, script, (ROOT / "docs" / "data" / "size-data.js").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>|<tmp>", text)


def test_the_site_links_to_the_page():
    index = (ROOT / "docs" / "index.html").read_text()
    assert 'href="size.html"' in index and 'href="size.html"' in (ROOT / "docs" / "compress.html").read_text()
    page = (ROOT / "docs" / "size.html").read_text()
    for target in ("index.html", "compress.html", "capacity.html"):
        assert f'href="{target}"' in page and (ROOT / "docs" / target).exists()
    for anchor in re.findall(r'<a href="#([a-z]+)"', page):
        assert f'<section id="{anchor}"' in page
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B4 |"))
    assert "size.html" in row and "no page yet" not in row
    assert "python scripts/build_size.py" in (ROOT / "docs" / "REPORT.md").read_text()
