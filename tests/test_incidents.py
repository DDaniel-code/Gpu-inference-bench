"""The stall rule, and the incident reviews in incidents/: what they quote is what the records give."""
from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gpubench import stalls

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("incident_evidence", ROOT / "scripts" / "incident_evidence.py")
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


# ---------- the rule ----------

def samples(utils: list[float], t0: float = 1000.0) -> list[dict]:
    return [{"unix_time": t0 + 0.5 * i, "util_pct": u, "mem_used_mib": 1.0, "power_w": 100.0 + u, "temp_c": 40.0}
            for i, u in enumerate(utils)]


def test_idle_spans_counts_only_long_idle_runs():
    busy, idle = [90.0], [0.0]
    s = samples(busy * 4 + idle * 3 + busy * 4 + idle * 6 + busy * 2 + idle * 4)
    spans = stalls.idle_spans(s, 1000.0, 1000.0 + 0.5 * len(s))
    # three idle samples are 1.5 s: a pause between batches, not counted
    assert [(x["start"], x["seconds"]) for x in spans] == [(1005.5, 3.0), (1009.5, 2.0)]
    assert spans[0]["power_min_w"] == 100.0


def test_idle_spans_look_only_inside_the_repeat_and_skip_missing_values():
    s = samples([0.0] * 10 + [90.0] * 10)
    assert stalls.idle_spans(s, 1005.0, 1010.0) == []            # the idle part is before the repeat
    s[3]["util_pct"] = None                                      # a sample nvidia-smi could not read ends the run
    assert [x["seconds"] for x in stalls.idle_spans(s, 1000.0, 1010.0)] == [3.0]


def write_raw(raw: Path, utils: list[float], wall_s: float) -> None:
    """A raw directory with one card and one stage of three repeats; `utils` are the samples of repeat 2."""
    gpu = raw / "testcard"
    stage = gpu / "model__stub"
    stage.mkdir(parents=True)
    rows, repeats, t = [], [], 5000.0
    for i in range(3):
        mine = utils if i == 1 else [95.0] * int(wall_s / 0.5)
        repeats.append({"prompt": "short", "concurrency": 4, "repeat": i, "t_start_unix": t, "t_end_unix": t + len(mine) * 0.5,
                        "wall_s": len(mine) * 0.5, "agg_output_tok_s": 1000.0 * wall_s / (len(mine) * 0.5)})
        rows += samples(mine, t)
        t += len(mine) * 0.5 + 1.0
    (stage / "repeats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in repeats))
    with gzip.open(gpu / "gpu_samples_test.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("utils, verdict, code", [
    ([95.0] * 40, "clean", 0),
    ([95.0] * 400 + [0.0] * 6 + [95.0] * 400, "short stalls", 0),      # 3 s in a stage of 600 s
    ([95.0] * 10 + [0.0] * 12 + [95.0] * 10, "stalled", 1),            # one span of 6 s
    ([95.0, 95.0] + ([0.0] * 5 + [95.0]) * 4, "stalled", 1),           # four spans of 2.5 s: a large share
])
def test_verdict_and_command_line(tmp_path, utils, verdict, code):
    write_raw(tmp_path, utils, wall_s=200.0 if len(utils) > 100 else 20.0)
    (stage,) = stalls.scan(tmp_path)
    assert stage["verdict"] == verdict
    done = subprocess.run([sys.executable, "-m", "gpubench.stalls", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == code and verdict in done.stdout


def test_a_stage_without_gpu_samples_is_not_called_clean(tmp_path):
    write_raw(tmp_path, [95.0] * 40, wall_s=20.0)
    for f in (tmp_path / "testcard").glob("gpu_samples_*"):
        f.unlink()
    assert stalls.scan(tmp_path)[0]["verdict"] == "no samples"


# ---------- the recorded runs ----------

@pytest.fixture(scope="module")
def recorded() -> list[dict]:
    return stalls.scan(ROOT / "results" / "raw")


def test_no_stage_in_the_summary_stalled(recorded):
    """A stage like the one of the second review must be set aside before it is summarised."""
    measured = [s for s in recorded if not s["set_aside"]]
    assert len(measured) == 24
    assert [f"{s['gpu']}/{s['stage']}" for s in measured if s["verdict"] not in ("clean", "short stalls")] == []


def test_the_rule_marks_the_stage_that_was_set_aside(recorded):
    aside = {s["stage"]: s for s in recorded if s["set_aside"]}
    assert aside["hermes3-llama3.1-8b__vllm"]["verdict"] == "stalled"
    # the other stage was set aside for another reason and turned out not to be disturbed
    assert aside["qwen2.5-7b__hf"]["verdict"] == "clean"


def test_cards_rented_alone_have_no_idle_span(recorded):
    assert all(s["verdict"] == "clean" for s in recorded if s["gpu"] in ("l4", "a10g", "l40s"))


# ---------- the reviews ----------

@pytest.fixture(scope="module")
def found() -> tuple[dict, dict]:
    return evidence.port_collision(), evidence.stalls()


def test_evidence_tables_are_current(found):
    first, second = found
    out = ROOT / "incidents" / "evidence"
    assert (out / "2026-12-04-measured-another-server.md").read_text() == evidence.port_collision_md(first), \
        "run scripts/incident_evidence.py"
    assert (out / "2026-12-04-server-stalls.md").read_text() == evidence.stalls_md(second), "run scripts/incident_evidence.py"


def test_first_review_quotes_the_records(found):
    first, _ = found
    text = (ROOT / "incidents" / "2026-12-04-measured-another-server.md").read_text()
    assert first["ready_line"] in text and first["quality_line"].split(": ")[1] in text
    assert first["error_message"].replace("`", "") in text
    assert f"{first['cells_failed']} of {first['cells_failed']} cells failed" in text
    assert f"has {first['gpu_samples']} samples" in text and f"{first['gpu_mem_max_mib']:.0f} MiB" in text
    assert first["job_start_utc"][11:19] in text and first["job_end_utc"][11:19] in text


def test_second_review_quotes_the_records(found):
    _, e = found
    bad = e["bad"]
    text = " ".join((ROOT / "incidents" / "2026-12-04-server-stalls.md").read_text().split())
    spans = [s["seconds"] for r in bad["rows"] for s in r["spans"]]
    assert f"{len(spans)} times, for {min(spans):.1f} to {max(spans):.1f} seconds each, {bad['idle_total']:.0f} seconds in all" in text
    assert f"({100 * bad['idle_share']:.1f} %)" in text
    late = e["late"]
    assert f"{len(late)} of those lines came" in text and f"{sum(1 for g in late if g['spans'])} of the {len(late)} late gaps" in text
    x = e["example"]
    assert f"all {x['held']} answers end at {x['held_end'][0]:.2f} s" in text
    assert f"waits until {x['late'][0][1]:.2f} s for its first token" in text
    w = e["writers"]["the stage with the stalls"]
    assert f"{w['access']:,} lines in the stage, next to {w['status']} status lines" in text
    assert w["jit_warnings"] == 0 and e["writers"]["same job, after"]["jit_warnings"] == 1
    for name, site in e["sites"].items():
        assert f"| {site['timed_s']:,.0f} | {site['spans']} |" in text, name
    short = e["short"]
    effects = [100 * (s["mean"] / s["mean_clean"] - 1) for s in short]
    assert f"{-max(effects):.1f} to {-min(effects):.1f} % lower" in text
    assert sum(1 for s in short if s["gpu"] == "a40") == 7 and "Seven of the ten" in text and e["a40_code"] in text
    assert sum(1 for s in short if s["stage"].endswith("__hf")) == 3 and "Three of the ten" in text
    assert all(s["status_gap"] is None or s["status_gap"] <= evidence.LATE_S for s in short)
