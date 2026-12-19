"""The size module before its first run: plans, pinned models, the fit arithmetic, comparison, job script. No GPU, no download."""
import gzip
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gpubench import compress, size

ROOT = Path(__file__).resolve().parent.parent
LISTED = yaml.safe_load((ROOT / "configs" / "models_size.yaml").read_text())
MODELS, LEFT_OUT = LISTED["models"], LISTED["left_out"]
PLANS = {part: yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
         for part, name in (("core", "plan_size"), ("h200", "plan_size_h200"), ("4bit", "plan_size_4bit"))}
CARDS = {"core": ["a40", "a100"], "h200": ["h200"], "4bit": ["a40", "a100"]}
DOC = (ROOT / "docs" / "PLAN_SIZE.md").read_text()


# ---------- plans and models ----------

def test_the_plans_change_only_the_size():
    earlier = yaml.safe_load((ROOT / "configs" / "plan_compress.yaml").read_text())
    for part, plan in PLANS.items():
        differs = [k for k in earlier if k not in ("name", "stages", "compare") and plan[k] != earlier[k]]
        assert differs == ["stuck_after_s"] and plan["stuck_after_s"] == 600, part      # the one changed value, with its reason in the plan
        names = [s["model"] for s in plan["stages"]]
        for s in plan["stages"]:
            assert {k: v for k, v in s.items() if k != "model"} == {"engine": "vllm", "concurrency": [1, 4, 16, 32, 64], "quality": True}
        assert len({MODELS[n]["bits"] for n in names}) == 1, part                       # one way of storing the weights within a part
        cfg = plan["compare"]
        assert cfg["baseline"] == names[0] and MODELS[names[0]]["params_b"] == 7.62      # the 7B model first: the baseline of the job
        by_size = sorted(names, key=lambda n: MODELS[n]["params_b"])
        assert cfg["steps"] == [list(pair) for pair in zip(by_size, by_size[1:])]         # each size with the next larger one
        assert cfg["alpha"] == round(0.05 / len(cfg["steps"]), 4)
        expected = cfg["expected"]
        assert set(expected) == {"weights_gib", "right", *CARDS[part]}
        assert set(expected["right"]) == set(names) and set(expected["weights_gib"]) == set(names) - {names[0]}
        for card in CARDS[part]:
            assert set(expected[card]) == set(names) - {names[0]}
            for one in expected[card].values():
                assert set(one["speed_ratio"]) == {"short/1", "short/64", "long/16"}
    assert [s["model"] for s in PLANS["core"]["stages"]] == ["qwen2.5-7b", "qwen2.5-14b", "qwen2.5-1.5b", "qwen2.5-0.5b"]
    assert [s["model"] for s in PLANS["h200"]["stages"]] == ["qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b"]
    # which part a model is listed under is the first plan that needs it
    for name, spec in MODELS.items():
        assert next(part for part, plan in PLANS.items() if name in [s["model"] for s in plan["stages"]]) == spec["part"]


def test_models_are_pinned_and_licensed():
    main = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    squeezed = yaml.safe_load((ROOT / "configs" / "models_compress.yaml").read_text())["models"]
    assert all(MODELS["qwen2.5-7b"][k] == v for k, v in main["qwen2.5-7b"].items())
    assert all(MODELS["qwen2.5-7b-gptq-int4"][k] == v for k, v in squeezed["qwen2.5-7b-gptq-int4"].items())
    assert [n for n, m in MODELS.items() if m.get("on_cluster")] == ["qwen2.5-7b", "qwen2.5-7b-gptq-int4"]
    assert set(MODELS) & set(main) == {"qwen2.5-7b"}                         # setup.sh downloads none of the new ones
    for m in [*MODELS.values(), *LEFT_OUT.values()]:
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and m["repo"].startswith("Qwen/Qwen2.5-")
        assert m["kv_bytes_per_token"] == 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * 2
    assert all(m["license"] == "Apache-2.0" for m in MODELS.values())
    assert {n: m["license"] for n, m in LEFT_OUT.items()} == {"qwen2.5-3b": "qwen-research", "qwen2.5-72b": "qwen"}
    assert len({m["revision"] for m in [*MODELS.values(), *LEFT_OUT.values()]}) == len(MODELS) + len(LEFT_OUT)


def test_the_document_lists_every_model_and_download():
    for m in MODELS.values():
        row = next(line for line in DOC.splitlines() if f"`{m['repo']}`" in line and line.startswith("|"))
        assert f"`{m['revision']}`" in row and f"| {m['license']} |" in row and f"| {m['download_gb']:.2f} GB |" in row
        assert row.rstrip().endswith("| no, already there |" if m.get("on_cluster") else "| yes |")
    new = {part: sum(m["download_gb"] for m in MODELS.values() if m["part"] == part and not m.get("on_cluster")) for part in PLANS}
    assert [round(v, 2) for v in new.values()] == [33.62, 65.53, 29.33]
    for text in ("| A | 0.5B, 1.5B, 14B | 33.62 GB |", "| B | 32B | 65.53 GB", "| C | 14B and 32B in 4 bits | 29.33 GB |", "| **128.48 GB** |"):
        assert text in DOC
    assert round(sum(new.values()), 2) == 128.48
    setup = (ROOT / "cluster" / "slurm" / "setup_size.sh").read_text()
    assert "33.6 GB for size" in setup and "65.5 GB for\n# size_h200" in setup and "29.3 GB for size_4bit" in setup
    for m in LEFT_OUT.values():
        assert f"`{m['repo']}`, {m['download_gb']:.2f} GB" in DOC and m["license"] in DOC


# ---------- which card holds which size ----------

def test_the_arithmetic_of_what_fits():
    plan = PLANS["core"]
    rows = {r["model"]: r["cards"] for r in size.fit({**MODELS, **LEFT_OUT}, plan["max_model_len"], plan["compare"]["long_tokens"])}
    published = size.cards()
    assert list(published) == ["a10g", "l4", "a100", "a40", "l40s", "h200"]            # by the memory the server may use
    for card, c in published.items():
        assert rows["qwen2.5-7b"][card]["tokens"] == c["base_tokens"]                    # where the arithmetic starts
    fits = {name: [card for card, c in cells.items() if c["fits"]] for name, cells in rows.items()}
    assert fits["qwen2.5-14b"] == ["a100", "a40", "l40s", "h200"] and fits["qwen2.5-32b"] == ["h200"] and fits["qwen2.5-72b"] == []
    assert fits["qwen2.5-32b-gptq-int4"] == ["a100", "a40", "l40s", "h200"] and len(fits["qwen2.5-0.5b"]) == 6
    assert (rows["qwen2.5-14b"]["a40"]["long_at_once"], rows["qwen2.5-14b"]["a100"]["long_at_once"]) == (9, 5)      # fewer than the 16 of the long/16 cell
    assert "room for about 9 long\n  conversations at once on the A40 and 5 on the A100, where the 7B model had 69 and 56" in DOC
    assert (rows["qwen2.5-7b"]["a40"]["long_at_once"], rows["qwen2.5-7b"]["a100"]["long_at_once"]) == (69, 56)
    assert (rows["qwen2.5-32b-gptq-int4"]["a40"]["long_at_once"], rows["qwen2.5-32b-gptq-int4"]["a100"]["long_at_once"]) == (12, 10)
    assert size.fit_markdown(size.fit({**MODELS, **LEFT_OUT}, plan["max_model_len"], plan["compare"]["long_tokens"])) in DOC


def test_the_arithmetic_repeats_what_the_compression_runs_measured():
    """The 8-bit and 4-bit 7B models were started on two cards: their room is known."""
    squeezed = yaml.safe_load((ROOT / "configs" / "models_compress.yaml").read_text())["models"]
    rows = {r["model"]: r["cards"] for r in size.fit(squeezed, 10240, 6400)}
    for card in ("a40", "a100"):
        measured = {v["model"]: v for v in json.loads((ROOT / "results" / "raw_compress" / card / "report.json").read_text())["variants"]}
        for name in ("qwen2.5-7b-gptq-int8", "qwen2.5-7b-gptq-int4"):
            assert measured[name]["graph"] == "compiled"                                  # a first start, like the published 16-bit one
            assert rows[name][card]["tokens"] == pytest.approx(measured[name]["cache_tokens"], rel=0.005)
    assert "gives 615,770 tokens of room for the 4-bit 7B model on the A40 and 532,826 on the\nA100, and the compression runs measured 615,424 and 531,456" in DOC
    assert (rows["qwen2.5-7b-gptq-int4"]["a40"]["tokens"], rows["qwen2.5-7b-gptq-int4"]["a100"]["tokens"]) == (615770, 532826)


def test_the_expected_ranges_hold_the_arithmetic():
    for part, plan in PLANS.items():
        rows = {r["model"]: r for r in size.fit(MODELS, plan["max_model_len"], plan["compare"]["long_tokens"])}
        expected = plan["compare"]["expected"]
        for name, (low, high) in expected["weights_gib"].items():
            assert low <= MODELS[name]["download_gb"] * 1e9 / 2**30 + 0.1 <= high, name       # the 7B model took 0.1 GiB beyond its files
        for card in CARDS[part]:
            for name, one in expected[card].items():
                low, high = one["cache_tokens"]
                assert low <= rows[name]["cards"][card]["tokens"] <= high, (name, card)
                assert rows[name]["cards"][card]["fits"]
                for lo, hi in one["speed_ratio"].values():
                    bigger = MODELS[name]["params_b"] > 7.62
                    assert 0 < lo < hi and (hi < 1 if bigger else lo > 1)
        order = sorted(expected["right"], key=lambda n: MODELS[n]["params_b"])
        assert all(expected["right"][a][1] <= expected["right"][b][1] for a, b in zip(order, order[1:]))


def test_the_document_states_the_expectations_of_the_plans():
    form = lambda x: f"{x / 1e6:.2f}" if x >= 1e6 else f"{x:,}"                              # noqa: E731
    for part, plan in PLANS.items():
        expected = plan["compare"]["expected"]
        for name, (low, high) in expected["weights_gib"].items():
            assert f"{low:g} to {high:g} GiB" in DOC
        for name, (low, high) in expected["right"].items():
            assert f"{low} to {high}" in DOC
        for card in CARDS[part]:
            for one in expected[card].values():
                low, high = one["cache_tokens"]
                assert f"{form(low)} to {form(high)}" in DOC, (low, high)
                for lo, hi in one["speed_ratio"].values():
                    assert f"{lo:.2f} to {hi:.2f} times" in DOC or f"{lo:.1f} to {hi:.1f} times" in DOC, (lo, hi)


# ---------- right answers ----------

def q(i, correct, tier="easy"):
    return {"id": f"q{i}", "correct": correct, "predicted": "A" if correct else "B", "tier": tier, "error": None, "prompt_tokens": 50}


def test_a_step_counts_what_the_larger_model_gains():
    small = {"model": "small", "passes": [[q(i, i < 60) for i in range(100)]]}
    large = {"model": "large", "passes": [[q(i, i < 55 or 60 <= i < 90) for i in range(100)]]}
    s = size.step(small, large, 0.025)
    assert (s["correct_before"], s["correct_after"], s["lost"], s["gained"], s["net_gained"]) == (60, 85, 5, 30, 25)
    assert s["seen"] and 0 < s["interval"][0] < 0.25 < s["interval"][1]                      # the interval is of the gain
    back = size.step(large, small, 0.025)
    assert back["net_gained"] == -25 and back["interval"] == [-s["interval"][1], -s["interval"][0]]
    same = size.step(small, small, 0.025)
    assert same["net_gained"] == 0 and not same["seen"]


def test_the_plan_s_table_of_smallest_differences():
    """docs/PLAN_SIZE.md says before the run what 450 questions can show between two different models."""
    for other_way in (0.02, 0.04, 0.06):
        cells = []
        for part in ("core", "h200"):
            d = compress.smallest_difference(other_way, 450, PLANS[part]["compare"]["alpha"])
            cells.append(f"{100 * d:.1f} points ({math.ceil(450 * d)} questions)")
        assert f"| {100 * other_way:g} % | {cells[0]} | {cells[1]} |" in DOC
    assert PLANS["4bit"]["compare"]["alpha"] == PLANS["h200"]["compare"]["alpha"]
    # how often two different models of the benchmark disagree, and what the 7B model leaves to gain
    runs = {m: [json.loads(x) for x in (ROOT / "results" / "raw" / "a40" / f"{m}__vllm" / "quality.jsonl").read_text().splitlines()]
            for m in ("qwen2.5-7b", "hermes3-llama3.1-8b", "granite3.3-8b")}
    assert sorted(compress.pair(runs[m], runs["qwen2.5-7b"], 0.025)["lost"] for m in ("hermes3-llama3.1-8b", "granite3.3-8b")) == [12, 17]
    assert "12 and 17 of the 450 questions (3 to 4 %)" in DOC
    right = {t: sum(r["correct"] for r in runs["qwen2.5-7b"] if r["tier"] == t) for t in ("easy", "medium", "hard")}
    assert right == {"easy": 143, "medium": 132, "hard": 112}
    assert "387 of the 450 right: 143 of the 150 easy ones, 132 of the 150 of\nmedium difficulty and 112 of the 150 hard ones" in DOC


# ---------- the whole way on the stand-in server ----------

@pytest.fixture(scope="module")
def stub_plan(tmp_path_factory):
    """The real plan of part A with the stand-in server in place of vLLM, three speeds, and fewer requests."""
    plan = json.loads(json.dumps(PLANS["core"]))
    plan.update(output_tokens=16, repeats=2, requests_per_repeat={1: 2, 4: 8, 16: 16}, request_timeout_s=30, start_timeout_s=60, stuck_after_s=30)
    plan["quality"]["limit"] = 30
    gaps = {"qwen2.5-7b": 0.008, "qwen2.5-14b": 0.016, "qwen2.5-1.5b": 0.004, "qwen2.5-0.5b": 0.008}
    for stage in plan["stages"]:
        stage.update(engine="stub", concurrency=[1, 4, 16], overrides={"stub_args": ["--ttft-base=0.01", f"--token-interval={gaps[stage['model']]}"]})
    path = tmp_path_factory.mktemp("plan") / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    return plan, path


@pytest.fixture(scope="module")
def stub_run(stub_plan, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "a40"
    subprocess.run([sys.executable, "-m", "gpubench.runner", "--plan", str(stub_plan[1]), "--models", "configs/models_size.yaml",
                    "--gpu", "a40", "--out", str(out)], cwd=ROOT, check=True, timeout=240)
    return out


def test_run_and_report_on_the_stand_in(stub_plan, stub_run):
    assert (stub_run / "COMPLETE").exists()
    rep = size.report(stub_run, stub_plan[0], MODELS)
    assert rep["complete"] and rep["baseline"] == "qwen2.5-7b"
    assert [v["model"] for v in rep["variants"]] == ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-7b", "qwen2.5-14b"]       # by size, not in the order they ran
    half, one, base, fourteen = rep["variants"]
    assert set(base["cells"]) == {"short/1", "short/4", "short/16", "long/1", "long/16"}
    assert all(s["verdict"] == "slower" and 0.45 < s["ratio"] < 0.65 for s in fourteen["cells"].values())       # 16 ms a token against 8
    assert all(s["verdict"] == "faster" and 1.5 < s["ratio"] < 2.1 for s in one["cells"].values())
    assert all(s["verdict"] == "no clear difference" or abs(s["ratio"] - 1) < 0.15 for s in half["cells"].values())
    for v in rep["variants"]:
        assert v["right"] is not None and v["questions"] == 30 and v["changed_by_itself"]["letter_changed"] == 0
        assert v["failed_requests"] == 0 and v["prompts_cut_differently"] == 0 and v["prompts_compared"] > 30
        assert v["weights_gib"] is None and v["long_at_once"] is None                # the stand-in has no memory to speak of
        # the stand-in reports a made-up card that is 87 % busy whenever it is sampled
        assert all(s["card_busy"] is (None if s["gpu_util"] is None else False) and s["gpu_util"] in (None, 87.0) for s in v["cells"].values())
    assert [(s["from"], s["to"]) for s in rep["steps"]] == [tuple(x) for x in stub_plan[0]["compare"]["steps"]]
    assert all(s["net_gained"] == 0 and not s["seen"] for s in rep["steps"])        # the stand-in answers alike whatever it is called
    seen = {e["what"]: e["as_expected"] for e in fourteen["expected"]}
    assert seen["weights_gib"] is None and seen["cache_tokens"] is None and seen["speed short/1"] is True and seen["right answers"] is False
    text = size.markdown(rep)
    assert "no difference in right answers was seen; a gain of up to" in text and "not stated" in text
    assert "The run is not complete" not in text and "long conversations at once, not the 16" not in text and "like for like" not in text


def test_report_says_what_a_reader_must_know(stub_plan, stub_run, tmp_path):
    run = tmp_path / "a40"
    shutil.copytree(stub_run, run)
    big = run / "qwen2.5-14b__stub"
    with gzip.open(big / "server.log.gz", "wt") as f:           # what a real server would write about a 14B model on an A40
        f.write("Model loading took 27.61 GiB memory and 60.1 seconds\nCompiling a graph for compile range (1, 8192) takes 20.00 s\n"
                "1.50 GiB for peak activation\nGPU KV cache size: 57,728 tokens\n")
    with gzip.open(run / "qwen2.5-7b__stub" / "server.log.gz", "wt") as f:       # and a 7B server that found its graph on disk
        f.write("Directly load AOT compilation from path x\nGPU KV cache size: 455,680 tokens\n")
    rows = [json.loads(x) for x in (big / "quality.jsonl").read_text().splitlines()]
    wrong = [r for r in rows if not r["correct"]]
    for r in wrong:
        r.update(correct=True, predicted=r.get("answer", "A"))
    rows[0]["prompt_tokens"] += 1
    (big / "quality.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name in ("qwen2.5-7b", "qwen2.5-14b", "qwen2.5-1.5b", "qwen2.5-0.5b"):       # a card that is busy, except with the smallest model one at a time
        path = run / f"{name}__stub" / "repeats.jsonl"
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for r in lines:
            r["gpu_util_mean"] = 55.0 if name == "qwen2.5-0.5b" and r["concurrency"] == 1 else 97.0
        path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    (run / "qwen2.5-1.5b__stub" / "stage.json").write_text(json.dumps({"status": "failed"}))
    rep = size.report(run, stub_plan[0], MODELS)
    fourteen, half = rep["variants"][3], rep["variants"][0]
    assert not rep["complete"] and fourteen["cache_tokens"] == 57728 and fourteen["long_at_once"] == 9
    assert rep["variants"][2]["graph"] == "loaded" and rep["variants"][2]["long_at_once"] == 455680 // 6400
    assert fourteen["cache_gib"] == round(57728 * 196608 / 2**30, 2) and fourteen["graph"] == "compiled"       # this model's own bytes per token
    assert {e["what"]: e["as_expected"] for e in fourteen["expected"]}["cache_tokens"] is True
    last = rep["steps"][-1]
    assert (last["from"], last["to"], last["lost"], last["gained"]) == ("qwen2.5-7b", "qwen2.5-14b", 0, len(wrong)) and fourteen["right"] == 30
    assert half["cells"]["short/1"]["card_busy"] is False and half["cells"]["short/16"]["card_busy"] is True
    text = size.markdown(rep)
    assert "**qwen2.5-14b: the room holds 9 long conversations at once, not the 16 that the long/16 cell sends." in text
    assert "qwen2.5-0.5b: in short/1, long/1 the card was busy less than 90 % of the time." in text and text.count("busy less than") == 1
    assert "The run is not complete" in text and "**qwen2.5-14b: 1 of" in text and "not compared like for like" in text
    if wrong:
        assert "qwen2.5-7b to qwen2.5-14b" in text


# ---------- the job ----------

def test_job_script():
    job = (ROOT / "cluster" / "slurm" / "job_size.sbatch").read_text()
    earlier = (ROOT / "cluster" / "slurm" / "job_compress.sbatch").read_text()
    for name in ("job_size.sbatch", "setup_size.sh"):
        subprocess.run(["bash", "-n", str(ROOT / "cluster" / "slurm" / name)], check=True)
    body = lambda text: text[text.index("#SBATCH --job-name"):].splitlines()               # noqa: E731
    changed = [(a, b) for a, b in zip([x for x in body(job) if "VLLM_DISABLE_COMPILE_CACHE" not in x], body(earlier)) if a != b]
    assert len(body(job)) == len(body(earlier)) + 1 and len(changed) == 4                # the compression job, but for these lines
    assert "export VLLM_DISABLE_COMPILE_CACHE=1" in job and "PLAN=${PLAN:-size}" in job
    assert "--models configs/models_size.yaml" in job and "-m gpubench.size --run" in job and "HF_HUB_OFFLINE=1" in job
    for line in ("#SBATCH --cpus-per-task=4", "#SBATCH --mem=32G", "#SBATCH --gpus=1"):
        assert line in job
    setup = (ROOT / "cluster" / "slurm" / "setup_size.sh").read_text()
    assert "configs/models_size.yaml" in setup and 'configs/plan_{plan}.yaml' in setup and "not downloading" in setup
    for part in ("size", "size_h200", "size_4bit"):
        assert (ROOT / "configs" / f"plan_{part}.yaml").exists() and part in setup


def test_the_cost_table_adds_up():
    charge = {"A40": 0.5, "A100": 1.0, "H200, `gpuH200x8`": 3.0}
    hours = {"2 h": 2.0, "1 h 15 min": 1.25}
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in DOC.splitlines() if re.match(r"\| [ABC] \| (A40|A100|H200)", line)]
    assert [(r[0], r[1]) for r in rows] == [("A", "A40"), ("A", "A100"), ("B", "H200, `gpuH200x8`"), ("C", "A40"), ("C", "A100")]
    limits = {}
    for part, job, minutes, expected, limit, at_limit in rows:
        assert float(at_limit.split()[0]) == charge[job] * hours[limit]
        assert abs(float(expected.split()[0]) - charge[job] * int(minutes.split()[0]) / 60) <= 0.05
        limits[part] = limits.get(part, 0) + charge[job] * hours[limit]
    assert limits == {"A": 2.25, "B": 3.75, "C": 2.25}
    for text in ("| **A** | | | **0.9 SU** | | **2.25 SU** |", "| **B** | | | **1.75 SU** | | **3.75 SU** |", "| **C** | | | **1.0 SU** | | **2.25 SU** |",
                 "| **All three** | | | **3.65 SU** | | **8.25 SU** |", "3.5 SU expected and 6.0 SU at most"):
        assert text in DOC


# ---------- nothing is claimed that is not there ----------

def test_prepared_means_nothing_has_run():
    assert not (ROOT / "results" / "raw_size").exists()
    assert "Status: prepared. Nothing has been downloaded and nothing has run on a GPU." in DOC and "No part is approved." in DOC
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B4 |"))
    assert "prepared" in row and "nothing downloaded, nothing run on a GPU" in row and "measured" not in row and "PLAN_SIZE.md" in row
    readme = (ROOT / "README.md").read_text()
    assert "Prepared, with nothing\ndownloaded and nothing run" in readme and "docs/PLAN_SIZE.md" in readme
    for page in ("index.html", "compress.html"):
        assert "PLAN_SIZE" not in (ROOT / "docs" / page).read_text()                 # the site says nothing about it yet
    assert "size" not in (ROOT / "docs" / "data" / "site-data.js").read_text().lower().replace("sizes of one model", "")


def test_the_new_files_name_no_user_and_no_site_path():
    private = re.compile(r"/projects/|/work/hdd|/u/|/Users/|/private/|@gmail|dt-login|gpu[a-e][0-9]{2,3}\b|[0-9]{12}")
    for path in ("docs/PLAN_SIZE.md", "configs/models_size.yaml", "configs/plan_size.yaml", "configs/plan_size_h200.yaml", "configs/plan_size_4bit.yaml",
                 "gpubench/size.py", "cluster/slurm/job_size.sbatch", "cluster/slurm/setup_size.sh"):
        assert not private.search((ROOT / path).read_text()), path
