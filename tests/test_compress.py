"""The compression module before its first run: plan, pinned models, comparison, job script. No GPU, no download."""
import gzip
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gpubench import compress
from gpubench.servers import Server

ROOT = Path(__file__).resolve().parent.parent
PLAN = yaml.safe_load((ROOT / "configs" / "plan_compress.yaml").read_text())
MODELS = yaml.safe_load((ROOT / "configs" / "models_compress.yaml").read_text())["models"]
NAMES = ["qwen2.5-7b", "qwen2.5-7b-gptq-int8", "qwen2.5-7b-gptq-int4"]
RAW = ROOT / "results" / "raw_compress"
CARDS = ["a40", "a100"]


# ---------- plan and models ----------

def test_the_plan_changes_only_the_bits():
    full = yaml.safe_load((ROOT / "configs" / "plan_full.yaml").read_text())
    for key in ("output_tokens", "repeats", "max_model_len", "requests_per_repeat", "vllm_args"):
        assert PLAN[key] == full[key], key
    assert [s["model"] for s in PLAN["stages"]] == NAMES == list(MODELS)
    for s in PLAN["stages"]:
        assert {k: v for k, v in s.items() if k != "model"} == {"engine": "vllm", "concurrency": [1, 4, 16, 32, 64], "quality": True}
    assert "quantization" not in " ".join(PLAN["vllm_args"])          # the checkpoint says how it is stored
    assert PLAN["start_timeout_s"] >= 1800 and PLAN["stuck_after_s"] == 300 and PLAN["quality"]["passes"] == 2
    assert PLAN["compare"]["baseline"] == NAMES[0] and set(PLAN["compare"]["expected"]) == set(NAMES[1:])


def test_models_are_pinned_and_the_baseline_is_the_benchmark_s():
    main = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    base = MODELS["qwen2.5-7b"]
    assert all(base[k] == v for k, v in main["qwen2.5-7b"].items())
    assert not set(NAMES[1:]) & set(main)                             # setup.sh does not download them
    for m in MODELS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and m["repo"].startswith("Qwen/Qwen2.5-7B-Instruct")
        assert m["kv_bytes_per_token"] == compress.KV_BYTES
    assert [m["bits"] for m in MODELS.values()] == [16, 8, 4]


# ---------- right answers ----------

def q(i, correct, letter=None, error=None, tier="easy"):
    return {"id": f"q{i}", "correct": correct, "predicted": letter or ("A" if correct else "B"), "tier": tier, "error": error, "prompt_tokens": 50}


def test_sign_test():
    assert compress.sign_test(0, 0) == 1 and compress.sign_test(5, 5) == 1
    assert compress.sign_test(6, 0) == pytest.approx(2 / 64) and compress.sign_test(0, 6) == compress.sign_test(6, 0)
    assert compress.sign_test(9, 1) == pytest.approx(22 / 1024)


def test_pairs_are_matched_by_question():
    base = [q(0, True), q(1, True), q(2, True), q(3, False), q(4, False, "B", tier="hard")]
    other = [q(4, False, "C", tier="hard"), q(3, True), q(2, True), q(1, False), q(0, False)]      # another order
    p = compress.pair(base, other, 0.05)
    assert (p["lost"], p["gained"], p["net_lost"], p["letter_changed"]) == (2, 1, 1, 4)
    assert p["lost_ids"] == ["q0", "q1"] and p["gained_ids"] == ["q3"] and p["correct_before"] - p["correct_after"] == p["net_lost"]
    assert p["tiers"]["hard"] == {"lost": 0, "gained": 0, "questions": 1}
    with pytest.raises(ValueError):
        compress.pair(base, other[:-1], 0.05)


def test_the_same_total_can_hide_changed_answers():
    """Lost 10, gained 10: the totals are equal, and the interval says how little that shows."""
    base = [q(i, i < 400) for i in range(450)]
    other = [q(i, 10 <= i < 410) for i in range(450)]
    p = compress.pair(base, other, 0.025)
    assert p["correct_before"] == p["correct_after"] == 400 and p["lost"] == p["gained"] == 10 and not p["seen"]
    assert p["interval"][1] > 0.02
    clean = compress.pair(base, base, 0.025)
    assert clean["interval"][1] < 0.006 and clean["letter_changed"] == 0


def test_interval_and_test_agree_on_clear_cases():
    for lost, gained, seen in ((20, 2, True), (3, 3, False), (12, 10, False), (14, 0, True)):
        lo, hi = compress.net_interval(lost, gained, 450, 0.025)
        assert lo < (lost - gained) / 450 < hi or math.isclose(lo, hi)
        assert (compress.sign_test(lost, gained) <= 0.025) == seen == (lo > 0)


def test_chance_to_see_is_the_share_of_simulated_runs():
    import random
    rng, alpha, n, net, gained = random.Random(1), 0.025, 450, 0.035, 0.01
    hits, runs = 0, 1500
    for _ in range(runs):
        u = [rng.random() for _ in range(n)]
        g = sum(x < gained for x in u)
        lost = sum(gained <= x < 2 * gained + net for x in u)
        hits += lost > g and compress.sign_test(lost, g) <= alpha
    assert hits / runs == pytest.approx(compress.chance_to_see(net, gained, n, alpha), abs=0.04)
    assert compress.chance_to_see(0.0, 0.01, n, alpha) <= alpha        # no real loss: seldom a false alarm


def test_the_plan_s_table_of_smallest_differences():
    """docs/PLAN_COMPRESS.md says before the run what 450 questions can show."""
    text = (ROOT / "docs" / "PLAN_COMPRESS.md").read_text()
    for gained in (0.0, 0.01, 0.02):
        d = compress.smallest_difference(gained, 450, PLAN["compare"]["alpha"])
        assert f"| {100 * gained:g} % | {100 * d:.1f} points ({math.ceil(450 * d)} questions) |" in text
    # how much answers of the same 16-bit model differed between cards in the published runs
    runs = {c: [json.loads(x) for x in (ROOT / "results" / "raw" / c / "qwen2.5-7b__vllm" / "quality.jsonl").read_text().splitlines()]
            for c in ("l4", "a10g", "l40s", "a40", "a100", "h200")}
    pairs = [compress.pair(runs[a], runs[b], 0.025) for a in runs for b in runs if a < b]
    assert max(p["letter_changed"] for p in pairs) == 6 and max(p["lost"] + p["gained"] for p in pairs) == 3
    assert "at most 6 of the 450 letters" in text and "at most 3 questions" in text


# ---------- memory and speed ----------

def test_memory_is_read_from_a_real_log():
    text = gzip.open(ROOT / "results" / "raw" / "a40" / "qwen2.5-7b__vllm" / "server.log.gz", "rt").read()
    m = compress.memory(text)
    assert m == {"graph": "compiled", "weights_gib": 14.29, "working_gib": 1.04, "cache_tokens": 447488, "cache_gib": 23.9, "kernel": None}
    assert compress.memory("INFO x Using MarlinLinearKernel for AutoGPTQLinearMethod\n")["kernel"] == "MarlinLinearKernel"
    assert compress.memory("")["weights_gib"] is None and compress.memory("")["graph"] is None
    # a later start of the same model finds its compiled graph on disk and sets less working memory aside
    later = compress.memory(gzip.open(RAW / "a40" / "qwen2.5-7b__vllm" / "server.log.gz", "rt").read())
    assert (later["graph"], later["working_gib"], later["weights_gib"]) == ("loaded", 0.53, 14.29)
    assert later["cache_tokens"] > m["cache_tokens"]


def test_speed_verdicts():
    f = compress.speed_ratio
    assert f([100, 101, 99], [150, 151, 149], 0.05)["verdict"] == "faster"
    assert f([100, 101, 99], [80, 81, 79], 0.05)["verdict"] == "slower"
    assert f([100, 101, 99], [103, 104, 103.5], 0.05)["verdict"] == "no clear difference"      # apart, but less than the margin
    assert f([100, 130, 90], [125, 120, 119], 0.05)["verdict"] == "no clear difference"        # more than the margin, but the repeats overlap


# ---------- the whole way on the stand-in server ----------

@pytest.fixture(scope="module")
def stub_plan(tmp_path_factory):
    """The real plan with the stand-in server in place of vLLM, three speeds, and fewer requests."""
    plan = json.loads(json.dumps(PLAN))
    plan.update(output_tokens=16, repeats=2, requests_per_repeat={1: 2, 4: 8, 16: 16}, request_timeout_s=30, start_timeout_s=60, stuck_after_s=30)
    plan["quality"]["limit"] = 30
    for stage, gap in zip(plan["stages"], (0.008, 0.005, 0.008)):
        stage.update(engine="stub", concurrency=[1, 4, 16], overrides={"stub_args": ["--ttft-base=0.01", f"--token-interval={gap}"]})
    path = tmp_path_factory.mktemp("plan") / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    return plan, path


@pytest.fixture(scope="module")
def stub_run(stub_plan, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "a40"
    subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", str(stub_plan[1]), "--models", "configs/models_compress.yaml",
                    "--gpu", "a40", "--out", str(out)], cwd=ROOT, check=True, timeout=180)
    return out


def test_run_and_report_on_the_stand_in(stub_plan, stub_run):
    assert (stub_run / "COMPLETE").exists()
    rep = compress.report(stub_run, stub_plan[0])
    assert rep["complete"] and [v["model"] for v in rep["variants"]] == NAMES
    base, eight, four = rep["variants"]
    assert set(base["cells"]) == {"short/1", "short/4", "short/16", "long/1", "long/16"}             # long/4 is skipped
    assert all(s["verdict"] == "faster" and 1.3 < s["ratio"] < 1.8 for s in eight["cells"].values())  # 5 ms a token against 8
    assert all(s["verdict"] == "no clear difference" or abs(s["ratio"] - 1) < 0.15 for s in four["cells"].values())
    for v in rep["variants"]:
        assert v["changed_by_itself"]["letter_changed"] == 0 and v["changed_by_itself"]["questions"] == 30      # asked twice
        assert v["prompts_compared"] > 30 and v["prompts_cut_differently"] == 0
        assert v["weights_gib"] is None                              # the stand-in has no weights and says nothing about them
    assert eight["answers"]["lost"] == eight["answers"]["gained"] == 0 and not eight["answers"]["seen"]
    assert {e["what"]: e["as_expected"] for e in eight["expected"]}["weights_gib"] is None
    text = compress.markdown(rep)
    assert "no difference in right answers was seen; a loss of up to" in text and "not stated" in text
    assert "The run is not complete" not in text


def test_report_sees_lost_answers_and_texts_cut_differently(stub_plan, stub_run, tmp_path):
    import shutil
    run = tmp_path / "a40"
    shutil.copytree(stub_run, run)
    for f in ("quality.jsonl", "quality_pass2.jsonl"):
        path = run / "qwen2.5-7b-gptq-int4__stub" / f
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        for r in [r for r in rows if r["correct"]][:7]:
            r.update(correct=False, predicted="C")
        rows[0]["prompt_tokens"] += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "qwen2.5-7b-gptq-int8__stub" / "stage.json").write_text(json.dumps({"status": "failed"}))
    rep = compress.report(run, stub_plan[0])
    four = rep["variants"][2]
    assert four["answers"]["lost"] == 7 and four["answers"]["seen"] and four["prompts_cut_differently"] == 1
    text = compress.markdown(rep)
    assert "a loss of right answers was seen" in text and "1 of" in text and "The run is not complete" in text


def small(tmp_path, **changes):
    plan = yaml.safe_load((ROOT / "configs" / "plan_stub.yaml").read_text())
    plan.update(prompt_lengths=["short"], requests_per_repeat={1: 2}, repeats=1,
                stages=[{"model": "stub-a", "engine": "stub", "concurrency": [1]}, {"model": "stub-b", "engine": "stub", "concurrency": [1]}])
    plan.update(changes)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    done = subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", str(tmp_path / "plan.yaml"), "--gpu", "l4", "--out", str(tmp_path / "out")],
                          cwd=ROOT, timeout=120, capture_output=True, text=True)
    return done, tmp_path / "out"


def test_a_server_that_hangs_ends_the_run(tmp_path):
    done, out = small(tmp_path, stuck_after_s=1, stub_args=["--ttft-base=30"])
    assert done.returncode == 3 and "STOPPED" in done.stdout
    stage = json.loads((out / "stub-a__stub" / "stage.json").read_text())
    assert stage["status"] == "failed" and "did not finish in 1 s" in stage["error"]
    assert not (out / "stub-b__stub").exists() and not (out / "COMPLETE").exists()      # no second wait
    assert json.loads((out / "env.json").read_text())["finished_utc"]


def test_a_server_that_is_not_ready_in_time_ends_the_run_only_if_the_plan_says_so(tmp_path):
    (tmp_path / "x").mkdir()
    done, out = small(tmp_path / "x", stuck_after_s=60, start_timeout_s=0)
    assert done.returncode == 3 and not (out / "stub-b__stub").exists()
    (tmp_path / "y").mkdir()
    done, out = small(tmp_path / "y", start_timeout_s=0)               # other plans: one broken stage does not stop the others
    assert done.returncode == 0 and (out / "stub-b__stub" / "DONE").read_text().strip() == "failed"


# ---------- the job ----------

def test_the_server_runs_in_the_environment_that_started_it():
    """bin/vllm names the environment it was installed in on its first line; a copy on the node's disk must not go back there."""
    cmd = Server("vllm", "m", "/models/m", PLAN, Path("unused.log"), port=1).command()
    assert cmd[0] == sys.executable and cmd[1] == str(Path(sys.executable).parent / "vllm") and cmd[2] == "serve"


def test_job_script():
    job = (ROOT / "cluster" / "slurm" / "job_compress.sbatch").read_text()
    subprocess.run(["bash", "-n", str(ROOT / "cluster" / "slurm" / "job_compress.sbatch")], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "cluster" / "slurm" / "setup_compress.sh")], check=True)
    assert "packs/venv.tar" in job and "local_env.sh" in job and "--stop-before" in job
    assert 'if [ $rc -eq 3 ]; then stop' in job and 'if [ $rc -eq 124 ]; then stop' in job
    assert "--models configs/models_compress.yaml" in job and "HF_HUB_OFFLINE=1" in job
    full = (ROOT / "cluster" / "slurm" / "job.sbatch").read_text()
    for line in ("#SBATCH --cpus-per-task=4", "#SBATCH --mem=32G", "#SBATCH --gpus=1"):
        assert line in job and line in full                             # the job shape of the serving runs


def test_measured_means_the_records_are_here():
    """The map calls the step measured only with complete records of every card the README names."""
    roadmap = {s["id"]: s for s in yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())["stages"]}
    assert roadmap["compress"]["status"] == "measured"
    assert sorted(p.name for p in RAW.iterdir() if p.is_dir()) == sorted(CARDS)
    for card in CARDS:
        assert (RAW / card / "COMPLETE").exists()
        assert all((RAW / card / f"{n}__vllm" / "DONE").exists() for n in NAMES)
    assert "nothing has run" not in (ROOT / "docs" / "PLAN_COMPRESS.md").read_text()


@pytest.fixture(scope="module")
def reports():
    return {card: compress.report(RAW / card, PLAN) for card in CARDS}


def test_the_stored_reports_are_what_the_program_makes_of_the_records(reports):
    for card in CARDS:
        assert json.loads((RAW / card / "report.json").read_text()) == json.loads(json.dumps(reports[card]))
        assert (RAW / card / "report.md").read_text() == compress.markdown(reports[card])


def test_the_three_checks_of_the_plan(reports):
    kernels = set()
    for card in CARDS:
        rep, env = reports[card], json.loads((RAW / card / "env.json").read_text())
        assert rep["complete"] and env["invocations"] == 1                      # one job, started once
        for v in rep["variants"]:
            assert v["revision"] == MODELS[v["model"]]["revision"]
            assert v["prompts_compared"] == 610 and v["prompts_cut_differently"] == 0   # 1: the same work
            requests = compress.jsonl(RAW / card / f"{v['model']}__vllm" / "requests.jsonl")
            assert len(requests) == 864 and all(r["ok"] and r["completion_tokens"] == 128 for r in requests)   # 3: nothing failed
            for name in ("quality.jsonl", "quality_pass2.jsonl"):
                replies = compress.jsonl(RAW / card / f"{v['model']}__vllm" / name)
                assert len(replies) == 450 and not any(r["error"] or r["predicted"] is None for r in replies)
            if v["model"] != rep["baseline"]:
                kernels.add(v["kernel"])
    assert kernels == {"MarlinLinearKernel"}                                    # 2: the same routine on both cards


def test_the_baseline_repeats_the_published_serving_runs(reports):
    """The 16-bit model of these jobs against results/raw/ of the same card: the conditions were the same."""
    for card in CARDS:
        old = {}
        for r in compress.jsonl(ROOT / "results" / "raw" / card / "qwen2.5-7b__vllm" / "repeats.jsonl"):
            old.setdefault(f"{r['prompt']}/{r['concurrency']}", []).append(r["agg_output_tok_s"])
        for cell, s in reports[card]["variants"][0]["cells"].items():
            assert s["tok_s"] == pytest.approx(sorted(old[cell])[1], rel=0.011)


def test_the_readme_of_the_records_quotes_the_reports(reports):
    text = (RAW / "README.md").read_text()
    row = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]] for line in text.splitlines() if line.startswith("| ")}
    by = {card: {v["model"]: v for v in reports[card]["variants"]} for card in CARDS}
    for card, label in (("a40", "A40"), ("a100", "A100")):
        assert row[f"{label}: room for conversations, tokens"] == [f"{by[card][n]['cache_tokens']:,}" for n in NAMES]
        assert row[f"{label}: the same in GiB"] == [str(by[card][n]["cache_gib"]) for n in NAMES]
    assert row["Weights in memory, GiB"] == [str(by["a40"][n]["weights_gib"]) for n in NAMES] == [str(by["a100"][n]["weights_gib"]) for n in NAMES]
    for cell in by["a40"][NAMES[0]]["cells"]:
        prompt, users = cell.split("/")
        want = [f"{by[card][n]['cells'][cell]['ratio']:.2f}" for n in NAMES[1:] for card in CARDS]
        speeds = [f"{by[card][n]['cells'][cell]['tok_s']:,.0f}" for card in CARDS for n in NAMES]
        assert f"| {prompt} / {users} | {' | '.join(want)} |" in text and f"| {prompt} / {users} | {' | '.join(speeds)} |" in text
    for card, label in (("a40", "A40"), ("a100", "A100")):
        for n, bits in zip(NAMES[1:], ("8 bit", "4 bit")):
            a = by[card][n]["answers"]
            lo, hi = (100 * x for x in a["interval"])
            assert (f"| {label} | {bits} | {a['correct_before']} | {a['correct_after']} | {a['lost']} | {a['gained']} | {a['net_lost']} | "
                    f"{lo:.1f} to {hi:.1f} | {a['p']:.3f} | {a['letter_changed']} |") in text
            assert not a["seen"]                                                # "No loss was seen"
    # the first start of the 16-bit model, which the README compares the room with
    import pandas as pd
    stages = pd.read_csv(ROOT / "results" / "summary" / "stages.csv")
    stages = stages[(stages.model == "qwen2.5-7b") & (stages.engine == "vllm")].set_index("gpu")
    for card in CARDS:
        first = int(stages.loc[card, "kv_cache_tokens"])
        for n in NAMES[1:]:
            more = by[card][n]["cache_tokens"] - first
            assert f"{more:,}" in text and f"({100 * more / first:.0f} %)" in text
        assert f"{first:,}" in text and by[card][NAMES[0]]["graph"] == "loaded" and by[card][NAMES[1]]["graph"] == "compiled"


def test_the_report_says_when_the_room_is_not_compared_like_for_like(reports):
    text = compress.markdown(reports["a40"])
    assert "not compared like for like" in text and "0.53 GiB" in text and "1.03 GiB" in text
    even = json.loads(json.dumps(reports["a40"]))
    for v in even["variants"]:
        v["graph"] = "compiled"
    assert "not compared like for like" not in compress.markdown(even)


def test_published_records_name_no_user_and_no_site_path():
    words = re.compile("|".join(["/proj" + "ects/", "/work" + "/hdd", "/" + "u/", "/t" + "mp/", "/Use" + "rs/", r"\bgpu[a-e][0-9]{2,3}\b", "@gm" + "ail"]))
    for path in sorted(RAW.rglob("*")):
        if path.is_file() and not path.name.startswith("gpu_samples"):
            text = (gzip.open(path, "rt", errors="replace") if path.suffix == ".gz" else path.open(errors="replace")).read()
            assert not words.search(text), path
