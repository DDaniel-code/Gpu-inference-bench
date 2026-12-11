"""docs/tune.html shows what the fine-tuning records give, nothing typed in by hand."""
from __future__ import annotations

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


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "tune-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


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


def test_generated_file_is_current():
    assert (ROOT / "docs" / "data" / "tune-data.js").read_text() == build_tune.text(build_tune.build()), "run scripts/build_tune.py"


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


def test_page_has_no_numbers_of_its_own(published):
    page = (ROOT / "docs" / "tune.html").read_text()
    script = (ROOT / "docs" / "assets" / "tune.js").read_text()
    body = re.sub(r"<head>.*?</head>", "", page, flags=re.S)
    assert not re.search(r"\d+(\.\d+)? ?(s|seconds|times|GB|tokens|%)\b", re.sub(r"<[^>]+>", " ", body)), "a figure typed into the page"
    quoted = re.findall(r'"[^"]*"', script)
    for m in published["methods"]:
        for s in m["speed"]:
            assert s["tok_s_text"] is None or not any(s["tok_s_text"] in q for q in quoted)
        for n in m["need"]:
            assert n["peak_text"] is None or not any(n["peak_text"] + " GB" in q for q in quoted)
    assert "data/tune-data.js" in page and "window.TUNE_DATA" in script
    # the page says what was not measured
    assert "Only the cost of a step was measured" in re.sub(r"<[^>]+>", "", page).replace("\n   ", "")
    assert "Each card was measured once" in page and "Whether the model learns anything" in page
