"""docs/watch.html shows what the records and the rule file give, nothing typed in by hand."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_watch", ROOT / "scripts" / "build_watch.py")
build_watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_watch)


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "watch-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def test_generated_file_is_current(published):
    assert (ROOT / "docs" / "data" / "watch-data.js").read_text() == build_watch.text(build_watch.build()), "run scripts/build_watch.py"


def test_recordings_are_the_recorded_ones(published):
    stalled, again = published["runs"]["stalled"], published["runs"]["again"]
    assert len(stalled["alerts"]) == 12 and again["alerts"] == []
    assert len(stalled["t"]) == len(stalled["util"]) == len(stalled["open"]) > 700
    assert stalled["t"] == sorted(stalled["t"]) and 0 <= min(stalled["util"]) and max(stalled["util"]) <= 100
    for a in stalled["alerts"]:
        assert a["from"] < a["fired"] <= a["to"] and a["wait_text"] == "2.0" and a["open"] >= 1
        inside = [u for t, u in zip(stalled["t"], stalled["util"]) if a["from"] <= t < a["to"]]
        assert inside and max(inside) <= 5                              # every shaded span is an idle GPU
    assert (stalled["idle_text"], stalled["timed_text"], stalled["idle_share_text"], stalled["longest_text"]) == ("76", "307", "24.7", "14.5")


def test_rules_and_counts_come_from_their_sources(published):
    config = yaml.safe_load((ROOT / "observability" / "rules.yaml").read_text())
    assert [(r["name"], r["severity"], r["summary"]) for r in published["rules"]] == \
        [(r["name"], r["severity"], r["summary"]) for r in config["rules"]]
    assert len(published["objectives"]) == len(config["slos"])
    assert published["elsewhere"]["aws"]["alerts"] == 0 and published["elsewhere"]["cluster"]["alerts"] == 10


def test_page_has_no_numbers_of_its_own():
    page = (ROOT / "docs" / "watch.html").read_text()
    script = (ROOT / "docs" / "assets" / "watch.js").read_text()
    for figure in ("14.5", "24.7", "25,085", "9,839"):
        assert figure not in page and figure not in script
    assert "data/watch-data.js" in page and "window.WATCH_DATA" in script
