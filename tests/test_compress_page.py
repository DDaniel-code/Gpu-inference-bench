"""docs/compress.html shows what the compression records give, nothing typed in by hand."""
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
RAW = ROOT / "results" / "raw_compress"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_compress", ROOT / "scripts" / "build_compress.py")
build_compress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_compress)

CARDS = ("a40", "a100")
NAMES = ("qwen2.5-7b", "qwen2.5-7b-gptq-int8", "qwen2.5-7b-gptq-int4")
PLAN = yaml.safe_load((ROOT / "configs" / "plan_compress.yaml").read_text())


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "compress-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


@pytest.fixture(scope="module")
def reports() -> dict:
    """card -> version -> the row of the stored report"""
    return {c: {v["model"]: v for v in json.loads((RAW / c / "report.json").read_text())["variants"]} for c in CARDS}


def test_generated_file_is_current():
    assert (ROOT / "docs" / "data" / "compress-data.js").read_text() == build_compress.text(build_compress.build()), "run scripts/build_compress.py"


def test_page_data_is_the_reports(published, reports):
    assert [c["id"] for c in published["cards"]] == list(CARDS) and [v["key"] for v in published["variants"]] == list(NAMES)
    assert [v["bits"] for v in published["variants"]] == [16, 8, 4] and published["judge"] == "a40"
    for v in published["variants"]:
        assert v["weights_gb"] == pytest.approx(reports["a40"][v["key"]]["weights_gib"] * 2**30 / 1e9, abs=0.006)
        assert reports["a40"][v["key"]]["weights_gib"] == reports["a100"][v["key"]]["weights_gib"]
        assert "{" not in v["what"]
    total = {c["id"]: c["memory_gb"] for c in published["cards"]}
    assert len(published["memory"]) == 6
    for m in published["memory"]:
        rep = reports[m["card"]][m["variant"]]
        assert m["room_tokens"] == rep["cache_tokens"]
        assert m["room_gb"] == pytest.approx(rep["cache_tokens"] * compress.KV_BYTES / 1e9, abs=0.006)
        # the three parts of a bar are the whole card, and none is negative
        assert m["weights_gb"] + m["room_gb"] + m["rest_gb"] == pytest.approx(total[m["card"]], abs=0.02) and m["rest_gb"] > 0
    assert len(published["speed"]) == 2 * 3 * 7 and len(published["loads"]) == 7
    for s in published["speed"]:
        cell = reports[s["card"]][s["variant"]]["cells"][s["load"]]
        assert s["tok_s"] == pytest.approx(cell["tok_s"], abs=0.06)
        if s["variant"] == NAMES[0]:
            assert s["ratio"] is None and s["ratio_text"] is None
        else:
            assert s["ratio"] == pytest.approx(cell["ratio"], abs=0.001) and s["verdict"] == cell["verdict"]
            assert s["ratio"] <= published["speed_axis"]["max"]
            assert (s["verdict"] == "slower") == ("slower" in s["change_text"] and s["ratio"] < 1 - PLAN["compare"]["speed_margin"])
    for a in published["answers"]:
        rep = reports[a["card"]][a["variant"]]
        assert a["again_letters"] == rep["changed_by_itself"]["letter_changed"]
        if a["is_base"]:
            assert "lost" not in a
            continue
        got = rep["answers"]
        assert (a["lost"], a["gained"], a["net"], a["letters"]) == (got["lost"], got["gained"], got["net_lost"], got["letter_changed"])
        assert a["right"] == got["correct_after"] and max(a["lost"], a["gained"]) <= published["answers_axis"]["max"]
        assert float(a["high_text"]) == pytest.approx(100 * got["interval"][1], abs=0.05)
        assert float(a["would_show_text"]) == pytest.approx(100 * got["would_show"], abs=0.05)
    assert len(published["expected"]) == sum(len(reports["a40"][n]["expected"]) for n in NAMES[1:])
    for e in published["expected"]:
        assert e["held"] == all(v == "as expected" for v in e["verdict"].values())


def test_the_second_round_is_counted_from_the_records(published):
    """The page says which round it uses and what the other one gives."""
    def right(card: str, name: str, file: str) -> dict:
        return {r["id"]: r["correct"] for r in compress.jsonl(RAW / card / f"{name}__vllm" / file)}

    for card in CARDS:
        short = next(c["short"] for c in published["cards"] if c["id"] == card)
        say = published["say"]["second"][short]
        for i, name in enumerate(NAMES):
            first, second = right(card, name, "quality.jsonl"), right(card, name, "quality_pass2.jsonl")
            assert (say["right"][i], say["right_again"][i]) == (sum(first.values()), sum(second.values()))
            if i:
                base = right(card, NAMES[0], "quality_pass2.jsonl")
                lost = sum(base[q] and not second[q] for q in base)
                gained = sum(second[q] and not base[q] for q in base)
                assert say["second_net"][i - 1] == lost - gained
    assert published["say"]["second"]["A100"]["right"][0] != published["say"]["second"]["A100"]["right_again"][0]   # the page says they differ


def test_what_the_page_says_in_words(published, reports):
    say = published["say"]
    packed = NAMES[1:]
    alone = [reports[c][n]["cells"]["short/1"]["ratio"] for c in CARDS for n in packed]
    crowd = [reports[c][n]["cells"]["short/64"]["ratio"] for c in CARDS for n in packed]
    assert (float(say["alone_low"]), float(say["alone_high"])) == (pytest.approx(min(alone), abs=0.05), pytest.approx(max(alone), abs=0.05))
    assert (float(say["crowd_low"]), float(say["crowd_high"])) == (pytest.approx(min(crowd), abs=0.05), pytest.approx(max(crowd), abs=0.05))
    assert max(crowd) < min(alone)                                               # "little of that was left"
    for card, short in (("a40", "A40"), ("a100", "A100")):
        cell = reports[card][packed[0]]["cells"]["long/16"]
        assert cell["verdict"] == "slower" and int(say["heavy_slower"][short]) == round(100 * (1 - cell["ratio"]))
    assert not say["any_seen"]                                                   # "No loss of right answers was seen"
    assert say["right"] == [387, 386, 389] and say["letters"][1] > 3 * say["again_most"]    # "not chance"
    assert say["changed"][1] == say["lost"][1] + say["gained"][1]
    # every missed range was missed on the good side: faster than expected, or fewer right answers lost
    misses = [(e, v) for e in published["expected"] for v in e["verdict"].values() if v != "as expected"]
    assert misses and all((v == "above the range") == (e["kind"] == "speed") for e, v in misses)
    assert say["expected_held"] == sum(e["held"] for e in published["expected"]) < say["expected_all"]
    # the uneven start and the changed driver, which the page names as limits
    graphs = {reports[c][n]["graph"] for c in CARDS for n in packed}
    assert graphs == {"compiled"} and {reports[c][NAMES[0]]["graph"] for c in CARDS} == {"loaded"}
    assert all(c["driver"] != c["earlier_driver"] for c in published["cards"])
    assert 0 < float(say["base_repeat_text"]) < 2


def test_page_has_no_numbers_of_its_own(published):
    page = (ROOT / "docs" / "compress.html").read_text()
    script = (ROOT / "docs" / "assets" / "compress.js").read_text()
    body = re.sub(r"<head>.*?</head>", "", page, flags=re.S)
    body = re.sub(r'<p class="step">.*?</p>', "", body)                         # the sections' own numbers
    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body))
    assert not re.search(r"\d", plain), "a figure typed into the page"
    quoted = " ".join(re.findall(r'"[^"]*"', script))
    assert not re.search(r"\d+(\.\d+)? ?(GB|GiB|tokens|times|points|questions|%)", quoted.replace("10^9", "").replace("2^30", "")), "a figure typed into the script"
    for s in published["speed"]:
        assert s["ratio_text"] is None or f'"{s["ratio_text"]}' not in script
    assert "data/compress-data.js" in page and "window.COMPRESS_DATA" in script
    # the page says what it does not show
    assert "One way of compressing, one run on each card." in plain
    for phrase in ("Each card was measured once", "One way of compressing, one model", "Only questions with a letter as the answer",
                   "Wrong beforehand", "Not foreseen"):
        assert phrase in page
    for phrase in ("first round", "driver", "not the same model"):
        assert phrase in script
    # nothing that names a person, an account or a place on the cluster
    for text in (page, script, (ROOT / "docs" / "data" / "compress-data.js").read_text()):
        assert not re.search("/proj" + "ects/|/work" + r"/hdd|/" + r"u/|\bgpu[a-e][0-9]{2,3}\b|<root>|<home>", text)


def test_the_site_links_to_the_page():
    index = (ROOT / "docs" / "index.html").read_text()
    assert 'href="compress.html"' in index
    page = (ROOT / "docs" / "compress.html").read_text()
    for target in ("index.html", "tune.html", "capacity.html"):
        assert f'href="{target}"' in page and (ROOT / "docs" / target).exists()
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B3 |"))
    assert "compress.html" in row and "no page yet" not in row                      # other rows may still say that of their own step
