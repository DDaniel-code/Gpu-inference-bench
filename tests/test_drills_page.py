"""docs/drills.html shows what the drill records give, nothing typed in by hand."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "reliability" / "stub"
spec = importlib.util.spec_from_file_location("build_drills", ROOT / "scripts" / "build_drills.py")
build_drills = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_drills)


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "drills-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return [json.loads(line) for line in (RUN / "incidents.jsonl").read_text().splitlines()]


def test_generated_file_is_current():
    assert (ROOT / "docs" / "data" / "drills-data.js").read_text() == build_drills.text(build_drills.build()), "run scripts/build_drills.py"


def test_recorded_drills_are_complete(records):
    """What the page and the README say about the recorded run."""
    faults = [r["fault"] for r in records]
    assert sorted(set(faults)) == ["errors", "hang", "kill", "memory-held", "slow"] and all(faults.count(f) == 5 for f in set(faults))
    assert all(r["engine"] == "stub" and r["healthy_before"] and r["detected"] and r["recovered"] and not r["gave_up"] for r in records)
    assert all(r["verified_requests"] == 3 and 0 <= r["mttd_s"] < r["mttr_s"] for r in records)
    assert all(abs(sum(r["phases"].values()) - r["mttr_s"]) < 0.01 for r in records)        # the parts of the recovery add up
    assert all(r["load"]["failed_after_recovery"] == 0 and r["load"]["due_after_recovery"] > 0 for r in records)
    assert all(r["load"]["failed_during_incident"] >= 1 for r in records)                # every fault was felt by the users
    assert all(r["restarts_failed"] >= 1 for r in records if r["fault"] == "memory-held")
    assert all(r["restarts_failed"] == 0 for r in records if r["fault"] != "memory-held")
    phases = [r["phase_s"] for r in records if r["fault"] == "kill"]
    assert max(phases) - min(phases) > 0.15                                               # not all at the same point of the probe rhythm


def test_page_data_is_the_records(published, records):
    assert published["totals"]["drills"] == len(records) == sum(len(f["runs"]) for f in published["faults"])
    assert published["totals"]["detected"] == published["totals"]["recovered"] == len(records) and published["totals"]["failed_after"] == 0
    for f in published["faults"]:
        mine = [r for r in records if r["fault"] == f["key"]]
        assert [(run["mttd"], run["mttr"]) for run in f["runs"]] == [(r["mttd_s"], r["mttr_s"]) for r in mine]
        assert all(run["mttr"] <= published["axis_max"] for run in f["runs"]) and f["noticed_as"] and f["what"]
        assert "{" not in f["what"] + f["noticed_as"]
    assert published["ticks"][0] == 0 and published["ticks"][-1] == published["axis_max"]
    by_key = {f["key"]: f for f in published["faults"]}
    assert published["quickest"]["name"] in (by_key["kill"]["name"], by_key["memory-held"]["name"])
    assert published["slowest"]["name"] == by_key["hang"]["name"]


def test_page_has_no_numbers_of_its_own(published):
    page = (ROOT / "docs" / "drills.html").read_text()
    script = (ROOT / "docs" / "assets" / "drills.js").read_text()
    body = re.sub(r"<head>.*?</head>", "", page, flags=re.S)
    assert not re.search(r"\d+(\.\d+)? ?(s|seconds|times|requests)\b", re.sub(r"<[^>]+>", " ", body)), "a figure typed into the page"
    for f in published["faults"]:
        assert f["mttd_text"] not in re.findall(r'"[^"]*"', script)
    assert "data/drills-data.js" in page and "window.DRILLS_DATA" in script
    assert "stand-in" in page and "no GPU" in page                                        # the page says what the server was


def test_report_file_matches_the_records(records):
    from reliability import drills

    stored = json.loads((RUN / "report.json").read_text())
    assert stored["faults"] == json.loads(json.dumps(drills.report(records)))
    assert "on the stub server" in (RUN / "report.md").read_text().splitlines()[0]
