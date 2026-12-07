"""The explanation page in docs/ shows only what the summary tables say."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_site)


@pytest.fixture(scope="module")
def published() -> dict:
    text = (ROOT / "docs" / "data" / "site-data.js").read_text()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def test_generated_files_are_current(published):
    data = build_site.build()
    assert published == json.loads(json.dumps(data)), "run scripts/build_site.py"
    assert (ROOT / "docs" / "assets" / "token-race.svg").read_text() == build_site.race_svg(data), "run scripts/build_site.py"


def test_cells_match_the_summary_table(published):
    cells = pd.read_csv(ROOT / "results" / "summary" / "cells.csv")
    cells = cells[(cells.model == published["model"]["id"]) & (cells.engine == published["engine"])]
    assert len(published["cells"]) == len(cells)
    table = {(r.gpu, r.prompt, int(r.concurrency)): r for r in cells.itertuples()}
    for c in published["cells"]:
        row = table[(c["gpu"], c["prompt"], c["concurrency"])]
        assert c["status"] == row.status
        for key, column in [("tok_s", "agg_tok_s_mean"), ("per_request_tok_s", "req_tok_s_p50"),
                            ("ttft_p50_s", "ttft_p50_s"), ("usd_per_m_tokens", "usd_per_m_output_tokens")]:
            want = getattr(row, column)
            if isinstance(want, float) and math.isnan(want):
                assert c[key] is None      # not measured stays not measured: no value is filled in
            else:
                assert c[key] == pytest.approx(want, rel=1e-3)


def test_only_rented_cards_have_a_cost(published):
    price = {g["id"]: g["usd_per_hour"] for g in published["gpus"]}
    for c in published["cells"]:
        if price[c["gpu"]] is None:
            assert c["usd_per_m_tokens"] is None


def test_a_step_is_measured_only_with_results(published):
    measured = [s["id"] for s in published["roadmap"]["stages"] if s["status"] == "measured"]
    assert measured == ["serve"], "a newly measured step needs its results and its own check here"
    roadmap = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())
    assert {s["status"] for s in roadmap["stages"]} <= {"measured", "next", "planned"}

