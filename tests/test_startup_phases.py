"""The start-up phases are read correctly from a vLLM log, and the published table is what the recorded logs give."""
import subprocess
import sys
from pathlib import Path

import pytest

from reliability import startup

ROOT = Path(__file__).resolve().parent.parent

LOG = """\
W1206 05:31:29.326000 2025783 torch/_opaque_base.py:6] torch._opaque_base is deprecated
(APIServer pid=1) INFO 12-06 23:58:08 [startup.py:38]  version 0.34.0
(APIServer pid=1) INFO 12-06 23:58:10 [numa_utils.py:575] Automatic NUMA binding unavailable
(EngineCore pid=2) INFO 12-06 23:58:39 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='m'
(EngineCore pid=2) INFO 12-06 23:59:27 [default_loader.py:543] Loading weights took 18.55 seconds
(EngineCore pid=2) INFO 12-06 23:59:28 [model_runner.py:441] Model loading took 15.27 GiB memory and 31.9 seconds
(EngineCore pid=2) INFO 12-07 00:00:02 [monitor.py:62] [backbone] torch.compile took 24.27 s in total
(EngineCore pid=2) INFO 12-07 00:00:40 [core.py:451] init engine (profile, create kv cache, warmup model) took 72.4 s (compilation: 24.27 s)
(APIServer pid=1) INFO 12-07 00:00:42 [entry.py:139] Starting vLLM server on http://127.0.0.1:40565
(APIServer pid=1) INFO 12-07 00:05:00 [loggers.py:1] Avg prompt throughput: 0.0 tokens/s
"""


def test_parts_are_read_from_the_log_and_add_up():
    p = startup.phases(LOG, startup_s=317.0)
    # first line 23:58:08, engine 23:58:39, listening 00:00:42 on the next day: 154 s of log, so 163 s before it
    assert p == {"startup_s": 317.0, "before_first_line_s": 163.0, "engine_process_s": 31.0, "model_load_s": 31.9, "weights_s": 18.6,
                 "engine_init_s": 72.4, "compile_s": 24.3, "other_s": 18.7}
    assert sum(p[k] for k in startup.PARTS) == pytest.approx(p["startup_s"])
    assert p["weights_s"] <= p["model_load_s"] and p["compile_s"] <= p["engine_init_s"]


def test_a_log_without_a_completed_start_gives_nothing():
    assert startup.phases("stub server listening\n", 1.0) is None
    assert startup.phases(LOG[:LOG.index("(APIServer pid=1) INFO 12-07 00:00:42")], 300.0) is None       # died before listening
    assert startup.stamp("no time here") is None and startup.stamp("x INFO 02-29 12:00:00 y") is not None


def test_recorded_starts(tmp_path):
    rows = startup.scan()
    assert len(rows) == 19 and sum(r["set_aside"] for r in rows) == 1                      # 18 vLLM stages in the summary, 1 set aside
    for r in rows:
        assert sum(r[k] for k in startup.PARTS) == pytest.approx(r["startup_s"], abs=0.3)
        assert all(r[k] >= 0 for k in startup.PARTS) and r["weights_s"] <= r["model_load_s"]
    # what reliability/README.md says about them
    cluster = [r for r in rows if r["where"] == "cluster"]
    cloud = [r for r in rows if r["where"] == "cloud"]
    assert min(r["startup_s"] for r in cluster) > max(r["startup_s"] for r in cloud)
    assert all(r["before_first_line_s"] >= 60 for r in cluster) and all(r["before_first_line_s"] <= 31 for r in cloud)
    kept = [r for r in cluster if not r["set_aside"]]
    assert all(r["weights_s"] / r["startup_s"] < 0.16 for r in kept) and max(r["weights_s"] for r in kept) < 60
    assert sum(r["before_first_line_s"] > r["model_load_s"] for r in kept) == len(kept) == 9
    aside = next(r for r in rows if r["set_aside"])
    assert aside["weights_s"] > 100                                                         # the stage of the second incident review


def test_published_table_is_current():
    run = subprocess.run([sys.executable, "-m", "reliability.startup", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout
    text = (ROOT / "results" / "reliability" / "startup-phases.md").read_text()
    assert "| cluster | a40 | granite3.3-8b | 317 | 163 | 31 | 32 | 19 | 72 | 24 | 19 |" in text


def test_the_readme_quotes_the_recorded_starts():
    rows = startup.scan()
    kept = [r for r in rows if r["where"] == "cluster" and not r["set_aside"]]
    cloud = [r for r in rows if r["where"] == "cloud"]
    lo_hi = lambda rs, key: f"{min(r[key] for r in rs):.0f} to {max(r[key] for r in rs):.0f}"  # noqa: E731
    share = lambda rs, key: f"{min(100 * r[key] / r['startup_s'] for r in rs):.0f} to {max(100 * r[key] / r['startup_s'] for r in rs):.0f} %"  # noqa: E731
    text = " ".join((ROOT / "reliability" / "README.md").read_text().split())
    assert f"On the cluster a start took {lo_hi(kept, 'startup_s')} s, on the rented cloud instances {lo_hi(cloud, 'startup_s')} s" in text
    assert f"{lo_hi(kept, 'weights_s')} s, {share(kept, 'weights_s')} of the start" in text
    assert f"{lo_hi(kept, 'before_first_line_s')} s ({share(kept, 'before_first_line_s')} of the start), against {lo_hi(cloud, 'before_first_line_s')} s" in text
    largest = sum(max(startup.PARTS, key=lambda k: r[k]) == "before_first_line_s" for r in kept)
    assert (largest, len(kept), len(rows)) == (8, 9, 19) and "In eight of those nine" in text and "reads the 19 recorded" in text
    main = " ".join((ROOT / "docs" / "REPORT.md").read_text().split())
    assert f"On the cluster a start took {lo_hi(kept, 'startup_s')} s and reading the weights was {share(kept, 'weights_s')} of it" in main
    review = " ".join((ROOT / "incidents" / "2026-12-04-server-stalls.md").read_text().split())
    aside = next(r for r in rows if r["set_aside"])
    assert f"reading the weights took {aside['weights_s']:.0f} s in this start, against {lo_hi(kept, 'weights_s')} s in the nine other cluster starts" in review
