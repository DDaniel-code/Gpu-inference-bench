"""docs/capacity.html shows what the capacity records give, nothing typed in by hand."""
from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from capacity import plan

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "capacity"
spec = importlib.util.spec_from_file_location("build_capacity", ROOT / "scripts" / "build_capacity.py")
build_capacity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_capacity)

CARDS = ("a40", "a100")


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "capacity-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


@pytest.fixture(scope="module")
def reports() -> dict:
    return {c: json.loads((RAW / c / "report.json").read_text()) for c in CARDS}


def requests(card: str, run: str) -> list[dict]:
    return [json.loads(line) for line in (RAW / card / run / "requests.jsonl").read_text().splitlines()]


def test_generated_file_is_current():
    assert (ROOT / "docs" / "data" / "capacity-data.js").read_text() == build_capacity.text(build_capacity.build()), "run scripts/build_capacity.py"


def test_steps_are_the_reports(published, reports):
    assert [c["id"] for c in published["cards"]] == list(CARDS)
    for c in published["cards"]:
        rep = reports[c["id"]]
        assert (c["kept"], c["broke"]) == (rep["kept_rate"], rep["broke_rate"]) and not rep["kept_above_broken"]
        assert c["kept_text"] == f"{rep['kept_rate']:.2f}" and c["broke_text"] == f"{rep['broke_rate']:.2f}"
        assert len(c["runs"]) == len(rep["runs"])
        for shown, r in zip(c["runs"], rep["runs"]):
            assert (shown["rate"], shown["kept"]) == (r["rate"], r["kept"])
            assert (shown["first_share"], shown["answer_share"]) == (r["whole"]["first_token"], r["whole"]["answer"])
            # the chart's reading rule: the bar reaches the line exactly when the promise was kept
            assert (shown["answer_share"] >= published["promise"]["share"]) == shown["kept"]
            assert shown["answer_share"] <= shown["first_share"]
    promise = plan.load_promise()
    p = published["promise"]
    assert (float(p["first_text"]), float(p["answer_text"]), float(p["share_text"]), float(p["unanswered_text"])) == \
        (promise["first_token_s"], promise["answer_s"], 100 * promise["share"], 100 * promise["unanswered"])


def test_slider_is_the_plan(published, reports):
    d = published["demand"]
    assert 1 <= d["default"] <= d["max"] and d["spare"] == 1
    for c in published["cards"]:
        kept = reports[c["id"]]["kept_rate"]
        assert len(c["plan"]) == d["max"]
        for demand, row in enumerate(c["plan"], start=1):
            assert row["need"] == plan.cards(demand, kept)["to_keep_the_promise"] == math.ceil(demand / kept)
            assert 0 < row["used"] <= 100 and row["used"] == pytest.approx(100 * demand / (row["need"] * kept), abs=0.11)
            assert float(row["room_text"]) == pytest.approx(row["need"] * kept - demand, abs=0.051)
            assert row["need"] == 1 or (row["need"] - 1) * kept < demand          # one card fewer would be beyond the measured rate


def test_what_breaking_looks_like(published, reports):
    """The bars of section 4 are the records, and its sentences hold."""
    limit = published["promise"]["answer_s"]
    by = {}
    for c in published["cards"]:
        for shown, r in zip(c["runs"], reports[c["id"]]["runs"]):
            end = [x for x in requests(c["id"], r["run"]) if x["t_due"] >= r["seconds"] * 2 / 3]
            assert shown["wait_s"] == pytest.approx(sum(x["ttft_from_due_s"] for x in end) / len(end), abs=0.006)
            assert shown["wait_s"] + shown["write_s"] == pytest.approx(sum(x["e2e_from_due_s"] for x in end) / len(end), abs=0.011)
            by[(c["id"], "kept" if r["rate"] == c["kept"] else "broke" if r["rate"] == c["broke"] else r["rate"])] = shown
    for c in CARDS:
        assert by[(c, "kept")]["wait_s"] + by[(c, "kept")]["write_s"] < limit < by[(c, "broke")]["wait_s"] + by[(c, "broke")]["write_s"]
        assert by[(c, "broke")]["wait_s"] + by[(c, "broke")]["write_s"] <= published["time_axis"]["max"]
    a40, a100 = by[("a40", "broke")], by[("a100", "broke")]
    assert a40["first_share"] > 0.99 and a40["wait_s"] < 1 and a40["write_s"] > limit      # began at once, wrote too slowly
    assert a100["wait_s"] > 2 and a100["write_s"] < limit                                  # waited before the answer began


def test_the_places_were_full(published):
    """"All 256 places were taken" comes from the server's own log, not from a guess about its settings."""
    say, cards = published["say"], {c["id"]: c for c in published["cards"]}
    assert say["queue_card"] == "A100"
    logs = {c: build_capacity.server_log(c, 2026) for c in CARDS}
    everything = logs["a40"] + logs["a100"]
    assert max(x["running"] for x in everything) == say["places"] == 256
    waiting = [x for x in everything if x["waiting"] > 0]
    assert waiting and all(x["running"] >= 0.97 * say["places"] for x in waiting)          # nobody waits while places are free
    assert max(x["memory"] for x in everything) <= int(say["memory_text"])                 # and memory was not what ran out
    for c in CARDS:
        # the log's clock is read right: every step has its lines, and work only shows up inside the steps' times
        assert all(r["log_running"] > 0 for r in cards[c]["runs"])
        assert all(r["log_waiting"] == 0 for r in cards[c]["runs"] if r["kept"])
    a40, a100 = ([r for r in cards[c]["runs"] if not r["kept"]] for c in CARDS)
    assert a40[0]["log_waiting"] == 0 and a40[0]["log_running"] < say["places"]
    assert a100[0]["log_waiting"] > 0 and a100[0]["held_back"] == 0
    assert a40[1]["log_running"] == say["places"] and a40[1]["held_back"] > 0              # one step further the rest waited in the sender


def test_the_shortcut(published):
    say, cards = published["say"], {c["id"]: c for c in published["cards"]}
    assert cards["a100"]["peak"] < cards["a100"]["kept"] and cards["a40"]["peak"] > cards["a40"]["kept"]
    assert cards["a100"]["open_at_kept"] > cards["a100"]["peak_open"]
    for c in CARDS:
        assert say["by_peak"][c] == math.ceil(say["compared"] / cards[c]["peak"]) and say["by_promise"][c] == cards[c]["plan"][say["compared"] - 1]["need"]
        assert max(cards[c]["peak"], cards[c]["kept"]) <= published["rate_axis"]["max"]
    assert say["by_peak"]["a40"] == say["by_promise"]["a40"] and say["by_peak"]["a100"] != say["by_promise"]["a100"]     # "right for one card and wrong for the other"
    assert float(say["ratio_text"]) == pytest.approx(cards["a100"]["kept"] / cards["a40"]["kept"], abs=0.05)


def test_page_has_no_numbers_of_its_own(published):
    page = (ROOT / "docs" / "capacity.html").read_text()
    script = (ROOT / "docs" / "assets" / "capacity.js").read_text()
    body = re.sub(r"<[^>]+>", " ", re.sub(r"<head>.*?</head>", "", page, flags=re.S))
    assert not re.search(r"\d+(\.\d+)? ?(s|seconds|times|GB|tokens|requests|cards|%)\b", body), "a figure typed into the page"
    quoted = re.findall(r'"[^"]*"', script)
    for c in published["cards"]:
        for figure in [c["peak_text"]] + [r[k] for r in c["runs"] for k in ("rate_text", "requests_text")]:
            assert not any(figure in q for q in quoted)
    assert not any(str(published["say"]["places"]) in q for q in quoted)
    assert "data/capacity-data.js" in page and "window.CAPACITY_DATA" in script


def test_page_says_what_was_not_measured():
    flat = lambda f: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", (ROOT / "docs" / f).read_text()))  # noqa: E731
    page, script = flat("capacity.html"), (ROOT / "docs" / "assets" / "capacity.js").read_text()
    for part in ("Every step was run once, on one card of each kind", "there is no price here", "Only one card was ever measured at a time",
                 "assumes that requests are spread evenly", "All requests were one kind", "The H200.", "not taken from a real service"):
        assert part in page
    for part in ("not a measurement of several cards", "with more places was not tried", "that is a guess, not a measurement"):
        assert part in script
