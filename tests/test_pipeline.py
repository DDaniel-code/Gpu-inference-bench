"""End to end without a GPU: runner -> raw files -> summary tables, against the stub server."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from gpubench import summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bench")
    raw, out = tmp / "raw", tmp / "summary"
    # The label "l4" makes the summary apply the g6.xlarge price to the stub's numbers.
    subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", "configs/plan_stub.yaml",
                    "--gpu", "l4", "--out", str(raw / "l4")], cwd=ROOT, check=True, timeout=180)
    subprocess.run([sys.executable, "-m", "gpubench.summarize", "--raw", str(raw), "--out", str(out)],
                   cwd=ROOT, check=True, timeout=60)
    return raw / "l4" / "stub-model__stub", out


def test_raw_files(run):
    sdir, _ = run
    stage = json.loads((sdir / "stage.json").read_text())
    assert stage["status"] == "ok" and (sdir / "DONE").read_text().strip() == "ok"
    requests = [json.loads(x) for x in (sdir / "requests.jsonl").read_text().splitlines()]
    # short + medium cells: (2 + 8 requests) x 2 repeats each; the long cells fail in warm-up
    assert len(requests) == 2 * (2 + 8) * 2
    assert all(r["ok"] and r["completion_tokens"] == 16 for r in requests)
    cells = [json.loads(x) for x in (sdir / "cells.jsonl").read_text().splitlines()]
    assert [c["status"] for c in cells] == ["ok"] * 4 + ["failed"] * 2
    assert "simulated out of memory" in cells[-1]["error"]
    env = json.loads((sdir.parent / "env.json").read_text())
    assert env["gpu"]["name"] == "Fake GPU" and env["prompt_manifest"]["short"]["pool"] == 192
    assert list(sdir.parent.glob("gpu_samples_*.csv.gz"))


def test_summary_tables(run):
    _, out = run
    cells = pd.read_csv(out / "cells.csv")
    assert len(cells) == 6
    ok = cells[cells["status"] == "ok"]
    assert (ok["n_ok"] == ok["n_requests"]).all() and (ok["n_repeats"] == 2).all()
    # stub: TTFT = 0.02 s + 2e-6 s per prompt character, 2 ms per token, 16 tokens
    short1 = ok[(ok["prompt"] == "short") & (ok["concurrency"] == 1)].iloc[0]
    assert short1["ttft_p50_s"] == pytest.approx(0.02 + 2e-6 * 900, abs=0.05)
    assert short1["e2e_p50_s"] == pytest.approx(short1["ttft_p50_s"] + 15 * 0.002, abs=0.05)
    # the fake nvidia-smi always reports 87 % and 20000 MiB (very short repeats may hold no sample)
    assert set(ok["gpu_util_mean"].dropna()) <= {87} and set(ok["vram_peak_mib"].dropna()) <= {20000}
    # four concurrent clients -> about four times the throughput of one
    short4 = ok[(ok["prompt"] == "short") & (ok["concurrency"] == 4)].iloc[0]
    assert 2.0 < short4["agg_tok_s_mean"] / short1["agg_tok_s_mean"] < 4.8
    # cost = price / (tokens per hour) * 1e6, here with the g6.xlarge price
    expected = 0.8048 / (short4["agg_tok_s_mean"] * 3600) * 1e6
    assert short4["usd_per_m_output_tokens"] == pytest.approx(expected, rel=0.02)
    best = pd.read_csv(out / "best.csv")
    assert set(best["concurrency"]) == {4} and len(best) == 2
    quality = pd.read_csv(out / "quality.csv").iloc[0]
    assert quality["n"] == 39 or quality["n"] == 40
    assert 0 < quality["accuracy"] < 0.6          # the stub always answers "B"
    assert quality["invalid"] == 0


def test_resume_skips_finished_stages(run):
    sdir, _ = run
    before = (sdir / "requests.jsonl").stat().st_mtime
    res = subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", "configs/plan_stub.yaml",
                          "--gpu", "l4", "--out", str(sdir.parent)], cwd=ROOT, check=True, timeout=60,
                         capture_output=True, text=True)
    assert "already done" in res.stdout
    assert (sdir / "requests.jsonl").stat().st_mtime == before


def test_one_stage_per_call(tmp_path):
    """A plan can be run one stage per call, as on a batch queue with a short time limit."""
    import yaml

    plan = yaml.safe_load((ROOT / "configs" / "plan_stub.yaml").read_text())
    plan.update({"prompt_lengths": ["short"], "requests_per_repeat": {1: 2}, "repeats": 1,
                 "stages": [{"model": "stub-a", "engine": "stub", "concurrency": [1]},
                            {"model": "stub-b", "engine": "stub", "concurrency": [1]}]})
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "gpubench.runner", "--plan", str(tmp_path / "plan.yaml"), "--gpu", "l4",
           "--out", str(out), "--one-stage"]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=120)
    first = json.loads((out / "env.json").read_text())
    assert (out / "stub-a__stub" / "DONE").read_text().strip() == "ok"
    assert not (out / "stub-b__stub").exists() and not (out / "COMPLETE").exists()
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=120)
    second = json.loads((out / "env.json").read_text())
    assert (out / "stub-b__stub" / "DONE").read_text().strip() == "ok" and (out / "COMPLETE").exists()
    assert second["invocations"] == 2 and second["started_utc"] == first["started_utc"]


def test_no_stage_started_shortly_before_the_job_ends(tmp_path):
    """With --stop-before, a stage is only started while enough of the job's time is left."""
    import time

    import yaml

    plan = yaml.safe_load((ROOT / "configs" / "plan_stub.yaml").read_text())
    plan.update({"prompt_lengths": ["short"], "requests_per_repeat": {1: 2}, "repeats": 1,
                 "stages": [{"model": "stub-a", "engine": "stub", "concurrency": [1]}]})
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "gpubench.runner", "--plan", str(tmp_path / "plan.yaml"), "--gpu", "l4",
           "--out", str(out)]
    late = subprocess.run(cmd + ["--stop-before", str(time.time() + 300)], cwd=ROOT, check=True, timeout=120,
                          capture_output=True, text=True)
    assert "not starting another stage" in late.stdout + late.stderr
    assert not (out / "stub-a__stub").exists() and not (out / "COMPLETE").exists()
    subprocess.run(cmd + ["--stop-before", str(time.time() + 3600)], cwd=ROOT, check=True, timeout=120)
    assert (out / "stub-a__stub" / "DONE").read_text().strip() == "ok" and (out / "COMPLETE").exists()


def test_another_server_on_the_port_is_not_mistaken_for_ours(stub, tmp_path):
    """On a shared machine somebody else's server may answer on the port: it must not be measured."""
    from gpubench.servers import Server

    foreign = stub("--name", "somebody-elses-model")
    server = Server("stub", "stub-model", None, {}, tmp_path / "server.log", port=int(foreign.rsplit(":", 1)[1]))
    with pytest.raises(RuntimeError, match="not the one started here|server exited"):
        server.start(timeout_s=30)
    assert server.proc is None or server.proc.poll() is not None      # nothing of ours is left running

    own = Server("stub", "stub-model", None, {}, tmp_path / "server2.log")     # picks a free port itself
    assert own.port != server.port
    own.start(timeout_s=30)
    try:
        assert own.is_ours()
    finally:
        own.stop()


def test_stage_without_a_single_measured_cell_is_failed(tmp_path):
    """Such a stage is not 'ok': a later call of the runner repeats it."""
    import yaml

    plan = yaml.safe_load((ROOT / "configs" / "plan_stub.yaml").read_text())
    plan.update({"prompt_lengths": ["short"], "requests_per_repeat": {1: 2}, "repeats": 1,
                 "stub_args": ["--fail-over-chars=0"],
                 "stages": [{"model": "stub-a", "engine": "stub", "concurrency": [1], "quality": True}]})
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", str(tmp_path / "plan.yaml"), "--gpu", "l4",
                    "--out", str(out)], cwd=ROOT, timeout=120)
    stage = json.loads((out / "stub-a__stub" / "stage.json").read_text())
    assert stage["status"] == "failed" and "no cell could be measured" in stage["error"]
    assert (out / "stub-a__stub" / "DONE").read_text().strip() == "failed"
    assert not (out / "stub-a__stub" / "quality.jsonl").exists() and not (out / "COMPLETE").exists()
