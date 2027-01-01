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
    assert measured == ["train", "finetune", "compress", "serve"], "a newly measured step needs its results and its own check here"
    # train: the map quotes the minutes and the loss that the runs themselves wrote down, and every run finished
    first = next(s for s in published["roadmap"]["stages"] if s["id"] == "train")
    runs = {c: json.loads((ROOT / "results" / "raw_train" / c / "main" / "summary.json").read_text()) for c in ("a40", "a100", "h200")}
    assert all(r["status"] == "ok" and (ROOT / "results" / "raw_train" / c / "main" / "DONE").read_text().strip() == "ok" for c, r in runs.items())
    assert first["facts"][0] == "The same run on the A40, A100 and H200: " + ", ".join(f"{runs[c]['train_s'] / 60:.1f}" for c in ("a40", "a100")) + f" and {runs['h200']['train_s'] / 60:.1f} minutes of training"
    losses = [r["final"]["loss_32bit"] for r in runs.values()]                                 # the finished model evaluated as the page does
    report = json.loads((ROOT / "results" / "raw_train" / "report.json").read_text())
    assert first["facts"][1] == f"Held-out loss at the end: {min(losses):.3f} to {max(losses):.3f} on every card; {report['inside']} of {report['ranges']} expectations held"
    assert first["links"][0]["href"] == "train.html" and (ROOT / "docs" / "train.html").exists() and first["links"][1]["href"].endswith("results/raw_train/README.md")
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



def test_the_map_s_lines_about_model_size_come_from_the_records(published):
    """Model size is listed below the four steps: what the reports of complete runs hold, and on which card each size ran."""
    (item,) = published["roadmap"]["also_measured"]
    raw = ROOT / "results" / "raw_size"
    reports = {p.parent: json.loads(p.read_text()) for p in sorted(raw.glob("*/*/report.json"))}
    assert reports and all((d / "COMPLETE").exists() for d in reports)
    assert item["id"] == "size" and len(reports) == 5 and item["facts"][0].startswith("Sizes in billion parameters (B): ")
    label = lambda m: m.split("-")[1].upper()                                       # noqa: E731
    groups = item["facts"][0].split(": ", 1)[1].split("; ")
    for r in reports.values():
        # each run's sizes stand in one group, with its card: not every size ran on every card
        sizes = [label(v["model"]) for v in r["variants"]]
        want = ", ".join(sizes[:-1]) + f" and {sizes[-1]} with {r['variants'][0]['bits']}-bit weights on "
        assert any(g.startswith(want) and f"the {r['gpu'].upper()}" in g for g in groups), (want, groups)
    assert len(groups) == 3 and groups[1] == "7B, 14B and 32B with 16-bit weights on the H200"
    for r in reports.values():
        for s in r["steps"]:
            bits = next(v["bits"] for v in r["variants"] if v["model"] == s["to"])
            shown, hidden = item["facts"][1].split("; no difference seen from ")
            assert f"{label(s['from'])} to {label(s['to'])} ({bits} bit)" in (shown if s["seen"] else hidden)
    # every size of the plans has records, so the map names nothing as missing
    assert len(item["facts"]) == 2 and (raw / "16bit" / "h200" / "qwen2.5-32b__vllm" / "DONE").exists()
    assert item["links"][0]["href"] == "size.html" and (ROOT / "docs" / "size.html").exists()
    assert [l["href"].rsplit("/", 3)[1:] for l in item["links"][1:]] == [["results", "raw_size", "README.md"]]
    assert "No page yet" not in item["scope"]
    assert not any("maller and larger" in x for x in published["roadmap"]["also_planned"])
    script = (ROOT / "docs" / "assets" / "site.js").read_text()
    assert "also_measured" in script and "m.facts.forEach" in script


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
    readme = (ROOT / "docs" / "REPORT.md").read_text()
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
