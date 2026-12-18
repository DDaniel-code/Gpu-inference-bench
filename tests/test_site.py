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
    assert measured == ["finetune", "compress", "serve"], "a newly measured step needs its results and its own check here"
    # compress: the map's lines come from the reports of complete runs
    squeeze = next(s for s in published["roadmap"]["stages"] if s["id"] == "compress")
    reports = sorted((ROOT / "results" / "raw_compress").glob("*/report.json"))
    assert reports and all((p.parent / "COMPLETE").exists() for p in reports)
    weights = [v["weights_gib"] for v in json.loads(reports[0].read_text())["variants"]]
    assert squeeze["facts"][0].startswith(f"{len(reports)} GPUs") and all(f"{w * 2**30 / 1e9:.1f} GB" in squeeze["facts"][1] for w in weights)
    assert squeeze["links"][0]["href"] == "compress.html" and (ROOT / "docs" / "compress.html").exists()
    assert squeeze["links"][1]["href"].endswith("results/raw_compress/README.md")
    # fine-tune: every card of the page finished its run, and the map quotes the page's own counts
    tune = build_site.build_tune.build()
    raw = ROOT / "results" / "raw_finetune"
    assert tune["cards"] and all((raw / c["id"] / "COMPLETE").exists() for c in tune["cards"])
    step = next(s for s in published["roadmap"]["stages"] if s["id"] == "finetune")
    assert f"{tune['say']['combinations']} combinations tried, {tune['say']['ran']} ran" in step["facts"][1]
    assert step["links"][0]["href"] == "tune.html" and (ROOT / "docs" / "tune.html").exists()
    roadmap = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())
    assert {s["status"] for s in roadmap["stages"]} <= {"measured", "next", "planned"}



def test_memory_matches_the_summary_tables(published):
    env = pd.read_csv(ROOT / "results" / "summary" / "env.csv").set_index("gpu")
    stages = pd.read_csv(ROOT / "results" / "summary" / "stages.csv")
    stages = stages[(stages.model == published["model"]["id"]) & (stages.engine == published["engine"])].set_index("gpu")
    for g in published["gpus"]:
        assert g["cache_tokens"] == int(stages.loc[g["id"], "kv_cache_tokens"])
        assert g["cache_gb"] == pytest.approx(stages.loc[g["id"], "kv_cache_gib"] * 2**30 / 1e9, rel=1e-3)
        assert g["memory_gb"] == pytest.approx(env.loc[g["id"], "gpu_memory_mib"] * 2**20 / 1e9, rel=1e-3)
        # the model and its working memory have to fit in the card
        assert published["model"]["weights_gb"] + g["cache_gb"] < g["memory_gb"]


def test_page_prints_numbers_as_the_readme_tables_do(published):
    """Speeds and costs are formatted once, by the function that writes the README tables."""
    spec = importlib.util.spec_from_file_location("readme_tables", ROOT / "scripts" / "readme_tables.py")
    readme_tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(readme_tables)
    cells = pd.read_csv(ROOT / "results" / "summary" / "cells.csv")
    cells = cells[(cells.model == published["model"]["id"]) & (cells.engine == published["engine"])]
    table = {(r.gpu, r.prompt, int(r.concurrency)): r for r in cells.itertuples()}
    readme = (ROOT / "README.md").read_text()
    for c in published["cells"]:
        row = table[(c["gpu"], c["prompt"], c["concurrency"])]
        assert c["tok_s_text"] == readme_tables.num(row.agg_tok_s_mean)
        assert c["tok_s_text"] in readme
    js = (ROOT / "docs" / "assets" / "site.js").read_text()
    assert "function rate(" not in js and "function usd(" not in js
    svg = (ROOT / "docs" / "assets" / "token-race.svg").read_text()
    for c in published["cells"]:
        if c["prompt"] == published["race"]["prompt"] and c["concurrency"] in published["race"]["concurrency"]:
            assert f'>{c["tok_s_text"]}<' in svg
