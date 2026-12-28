"""The train-from-scratch module from text to records, at toy size on a processor.

A made-up text of a few hundred short "stories", a tokenizer made from it, a model of two small
layers: the same code that the job runs on a card, with a plan cut down to seconds.
"""
import copy
import gzip
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gpubench import train, train_run, train_text

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parent.parent
PLAN = train.load()
MARK = PLAN["tokenizer"]["end_of_story"]
WORDS = ("the a little big red blue fox dog cat bird girl boy went saw found liked wanted made gave took park house tree "
         "river ball cake book hat friend day night happy sad then and but so because very quickly slowly").split()


def story(numbers: np.random.Generator) -> str:
    return " ".join(str(numbers.choice(WORDS)) for _ in range(int(numbers.integers(20, 40)))).capitalize() + "."


def toy_plan() -> dict:
    plan = copy.deepcopy(PLAN)
    plan["data"]["files"] = {"train": {"name": "train.txt"}, "valid": {"name": "valid.txt"}}
    plan["tokenizer"]["vocab"] = 300
    plan["model"] = {"layers": 2, "width": 32, "heads": 4, "context": 16, "mlp_ratio": 4, "dropout": 0.0}
    plan["train"].update(batch=8, steps=60, precision="32-bit", compile=False)
    plan["train"]["optimizer"]["lr"] = 3.0e-3
    plan["train"]["schedule"]["warmup_steps"] = 5
    plan["eval"].update(every_steps=20, batches=2, levels=[5.5, 4.5, 0.5])
    plan["samples"].update(new_tokens=12, prompts=["The little fox", "A girl and a boy"])
    plan["grid"].update(warmup_steps=2, timed_steps=4, cells=[{"precision": "32-bit", "compile": False, "batch": 8},
                                                             {"precision": "mixed", "compile": False, "batch": 4}])
    plan["stop"].update(first_loss=[5.4, 6.0], loss_at_step={"step": 40, "above": 5.6})       # ln 300 = 5.70
    return plan


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The toy text as tokens, and the plan that goes with it."""
    base = tmp_path_factory.mktemp("train")
    numbers = np.random.Generator(np.random.PCG64(7))
    text = base / "text"
    text.mkdir()
    (text / "train.txt").write_text("".join(f"{story(numbers)}\n{MARK}\n" for _ in range(600)))
    (text / "valid.txt").write_text(f"\n{MARK}\n".join(story(numbers) for _ in range(40)))      # no mark after the last story
    plan = toy_plan()
    plan_file = base / "plan.yaml"
    import yaml
    plan_file.write_text(yaml.safe_dump(plan))
    assert train_text.main(["--plan", str(plan_file), "--text", str(text), "--out", str(base / "tokens")]) == 0
    return {"plan": plan, "plan_file": plan_file, "text": text, "tokens": base / "tokens", "base": base}


# ---------- the text as tokens ----------

def test_the_stories_of_a_file_without_the_mark(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text(f"One.\nStill one.\n{MARK}\n\nTwo.{MARK}{MARK}  Three. ")
    assert list(train_text.stories(f, MARK)) == ["One.\nStill one.", "Two.", "Three."]
    assert list(train_text.stories(f, MARK, block=5)) == ["One.\nStill one.", "Two.", "Three."]   # a mark cut by the end of a block


def test_the_token_files_hold_every_story_and_its_end(made):
    from tokenizers import Tokenizer

    meta = json.loads((made["tokens"] / "tokens.json").read_text())
    tok = Tokenizer.from_file(str(made["tokens"] / "tokenizer.json"))
    end = tok.token_to_id(MARK)
    assert tok.get_vocab_size() == 300 == meta["tokenizer"]["vocab"] and meta["tokenizer"]["end_id"] == end
    for split, stories in (("train", 600), ("valid", 40)):
        ids = np.fromfile(made["tokens"] / f"{split}.bin", dtype="<u2")
        m = meta[split]
        assert (m["stories"], m["tokens"]) == (stories, len(ids)) and int((ids == end).sum()) == stories and ids[-1] == end
        assert m["sha256"] == train_text.sha256_file(made["tokens"] / f"{split}.bin")
        assert m["characters"] == sum(len(s) for s in train_text.stories(made["text"] / f"{split}.txt", MARK))
    # the tokens give the text back, story by story, and the mark is never spelled out in pieces
    ids = np.fromfile(made["tokens"] / "valid.bin", dtype="<u2").tolist()
    first = ids[:ids.index(end)]
    assert tok.decode(first) == next(train_text.stories(made["text"] / "valid.txt", MARK))
    assert "endoftext" not in "".join(t for t in tok.get_vocab() if t != MARK)
    assert meta["needed"] == {"train": 60 * 8 * 16 + 1, "valid": 2 * 8 * 16 + 1} and train_text.enough(meta) == []
    # made once: a second call leaves the files alone
    before = (made["tokens"] / "train.bin").stat().st_mtime_ns
    assert train_text.main(["--plan", str(made["plan_file"]), "--text", str(made["text"]), "--out", str(made["tokens"])]) == 0
    assert (made["tokens"] / "train.bin").stat().st_mtime_ns == before


def test_a_text_too_short_for_the_plan_ends_with_code_3(made, tmp_path):
    import yaml

    plan = copy.deepcopy(made["plan"])
    plan["train"]["steps"] = 100_000
    f = tmp_path / "plan.yaml"
    f.write_text(yaml.safe_dump(plan))
    assert train_text.main(["--plan", str(f), "--text", str(made["text"]), "--out", str(tmp_path / "tokens")]) == 3


# ---------- the first weights ----------

def test_the_first_weights_are_the_same_every_time():
    plan = toy_plan()
    a, b = train.build_model(plan), train.build_model(plan)
    assert train.first_weights(a, plan) == train.first_weights(b, plan)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    assert train.first_weights(b, {**plan, "seed": 1}) != train.first_weights(a, plan)
    small, usual = a.layers[0].merge.weight.std().item(), a.layers[0].qkv.weight.std().item()
    assert usual == pytest.approx(0.02, rel=0.1) and small == pytest.approx(0.02 / math.sqrt(4), rel=0.15)
    assert all(float(layer.merge.bias.detach().abs().sum()) == 0 and float(layer.norm_a.weight.detach().sum()) == 32 for layer in a.layers)


# ---------- the run ----------

@pytest.fixture(scope="module")
def ran(made):
    out = made["base"] / "out"
    code = train_run.main(["--plan", str(made["plan_file"]), "--gpu", "toy", "--tokens", str(made["tokens"]), "--out", str(out), "--device", "cpu"])
    return {"out": out, "code": code}


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_main_run_writes_what_the_plan_says_is_recorded(made, ran):
    out, plan = ran["out"], made["plan"]
    assert ran["code"] == 0 and (out / "COMPLETE").exists() and (out / "main" / "DONE").read_text() == "ok\n"
    steps, evals = lines(out / "main" / "steps.jsonl"), lines(out / "main" / "evals.jsonl")
    summary = json.loads((out / "main" / "summary.json").read_text())
    assert [s["step"] for s in steps] == list(range(1, 61)) and [e["step"] for e in evals] == [20, 40, 60]
    assert all(set(s) == {"step", "loss", "lr", "seconds", "grad_norm"} for s in steps)
    assert [s["lr"] for s in steps] == [round(train.learning_rate(k, plan), 9) for k in range(60)]
    assert [e["tokens"] for e in evals] == [20 * 128, 40 * 128, 60 * 128] and all(e["held_out_tokens"] == 256 for e in evals)
    # it learns: the text is words drawn at random, so the loss falls from ln 300 towards the cost of a word
    assert 5.4 < steps[0]["loss"] < 6.0 and evals[-1]["loss"] < evals[0]["loss"] < steps[0]["loss"] and evals[-1]["loss"] < 4.5
    assert summary["status"] == "ok" and summary["steps"] == 60 and summary["tokens"] == 60 * 128 and summary["first_loss"] == steps[0]["loss"]
    assert summary["train_s"] == pytest.approx(sum(s["seconds"] for s in steps), abs=0.01) and summary["tok_s"] > 0
    assert summary["weights"] == train.parameters(plan)["all"] and summary["weight_decay_on"] == "tables and matrices"
    meta = json.loads((made["tokens"] / "tokens.json").read_text())
    assert summary["tokens_file_sha256"] == meta["train"]["sha256"] and json.loads((out / "tokens.json").read_text()) == meta
    order = train.window_order(meta["train"]["tokens"], 16, 0)
    assert summary["order_sha256"] == train_run.checksum(order.astype("<i8"))
    model = train.build_model(plan)
    assert summary["first_weights_sha256"] == train.first_weights(model, plan)
    # the levels: reached ones name the first evaluation at or under them, the others say so
    levels = {x["level"]: x for x in summary["levels"]}
    assert levels[5.5]["step"] == next(e["step"] for e in evals if e["loss"] <= 5.5) and levels[0.5]["step"] is None
    assert levels[5.5]["train_s"] <= summary["train_s"]
    # the whole held-out text, in the run's arithmetic and in 32 bits; the loss per character from the counts of the text
    final = summary["final"]
    assert final["held_out_tokens"] == (meta["valid"]["tokens"] - 1) // 16 * 16 and final["loss"] == final["loss_32bit"]
    assert final["loss_per_character"] == pytest.approx(final["loss"] * meta["valid"]["tokens"] / meta["valid"]["characters"], abs=1e-4)
    # the last weights are saved and are those the checksum names
    last = torch.load(out / "main" / "last_weights.pt")
    model.load_state_dict(last)
    assert not torch.equal(last["tokens.weight"], train.build_model(plan).tokens.weight)
    with gzip.open(next(out.glob("gpu_samples_*.csv.gz")), "rt") as f:
        assert f.readline().startswith("unix_time")


def test_the_samples_follow_the_openings(made, ran):
    from tokenizers import Tokenizer

    plan = made["plan"]
    samples = json.loads((ran["out"] / "main" / "samples.json").read_text())
    assert [(s["opening"], s["way"]) for s in samples] == [(0, "greedy"), (0, "temperature 0.8, seed 0"), (1, "greedy"), (1, "temperature 0.8, seed 0")]
    tok = Tokenizer.from_file(str(made["tokens"] / "tokenizer.json"))
    assert all(len(s["tokens"]) == 12 and s["text"] == tok.decode(s["tokens"], skip_special_tokens=False) for s in samples)
    # written again from the saved weights: the same tokens, because nothing random is drawn on the device
    model = train.build_model(plan)
    model.load_state_dict(torch.load(ran["out"] / "main" / "last_weights.pt"))
    again = train_run.write_samples(model, tok, plan, "cpu")
    assert [s["tokens"] for s in again] == [s["tokens"] for s in samples]


def test_the_timed_pieces_start_from_the_same_weights_and_text(made, ran):
    out = ran["out"]
    cells, steps = lines(out / "grid" / "cells.jsonl"), lines(out / "grid" / "steps.jsonl")
    summary = json.loads((out / "main" / "summary.json").read_text())
    main_steps = lines(out / "main" / "steps.jsonl")
    assert [c["status"] for c in cells] == ["ok", "ok"] and (out / "grid" / "DONE").read_text() == "ok\n"
    assert all(c["first_weights_sha256"] == summary["first_weights_sha256"] for c in cells)
    assert [c["tokens_per_step"] for c in cells] == [128, 64] and all(c["tok_s"] > 0 and c["compile_s"] is None for c in cells)
    mine = [s for s in steps if s["cell"] == 0]
    assert [s["timed"] for s in mine] == [False] * 2 + [True] * 4
    # the cell with the main run's setting repeats the main run's first steps: same weights, same pieces, same rate
    assert [s["loss"] for s in mine] == pytest.approx([s["loss"] for s in main_steps[:6]], abs=2e-3)
    assert cells[0]["loss_first"] == mine[0]["loss"] and cells[0]["step_s_median"] == pytest.approx(float(np.median([s["seconds"] for s in mine[2:]])), abs=1e-5)
    # a second call runs nothing again
    assert train_run.main(["--plan", str(made["plan_file"]), "--gpu", "toy", "--tokens", str(made["tokens"]), "--out", str(out), "--device", "cpu"]) == 0
    assert len(lines(out / "grid" / "cells.jsonl")) == 2 and len(lines(out / "main" / "steps.jsonl")) == 60


def run_with(made, tmp_path, change, *more: str):
    import yaml

    plan = copy.deepcopy(made["plan"])
    change(plan)
    f = tmp_path / "plan.yaml"
    f.write_text(yaml.safe_dump(plan))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        train_run.main(["--plan", str(f), "--gpu", "toy", "--tokens", str(made["tokens"]), "--out", str(out), "--device", "cpu", *more])
    return stop.value.code, out


def test_a_first_loss_that_is_not_that_of_an_empty_model_stops_the_run(made, tmp_path):
    code, out = run_with(made, tmp_path, lambda p: p["stop"].update(first_loss=[1.0, 2.0]))
    summary = json.loads((out / "main" / "summary.json").read_text())
    assert code == 3 and summary["status"] == "stopped" and "first step" in summary["stopped"] and summary["steps"] == 1
    assert (out / "main" / "DONE").read_text() == "stopped\n" and not (out / "COMPLETE").exists() and not (out / "grid").exists()


def test_settings_that_do_not_train_stop_the_run_at_the_step_the_plan_names(made, tmp_path):
    code, out = run_with(made, tmp_path, lambda p: p["stop"].update(loss_at_step={"step": 20, "above": 1.0}))
    summary = json.loads((out / "main" / "summary.json").read_text())
    assert code == 3 and summary["steps"] == 20 and "not under 1.0" in summary["stopped"] and len(lines(out / "main" / "steps.jsonl")) == 20


def test_a_token_file_that_was_changed_stops_the_run(made, tmp_path):
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    for f in made["tokens"].iterdir():
        (tokens / f.name).write_bytes(f.read_bytes())
    data = bytearray((tokens / "train.bin").read_bytes())
    data[10] ^= 1
    (tokens / "train.bin").write_bytes(data)
    with pytest.raises(SystemExit) as stop:
        train_run.main(["--plan", str(made["plan_file"]), "--gpu", "toy", "--tokens", str(tokens), "--out", str(tmp_path / "out"), "--device", "cpu"])
    assert stop.value.code == 3 and not (tmp_path / "out" / "main").exists()


def test_a_cell_is_not_started_when_the_job_is_nearly_over(made, tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("GPUBENCH_JOB_END", str(time.time() + 60))            # one minute left; the plan wants ten
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpuA40x4")
    out = tmp_path / "out"
    code = train_run.main(["--plan", str(made["plan_file"]), "--gpu", "toy", "--tokens", str(made["tokens"]), "--out", str(out), "--device", "cpu",
                           "--does", "grid"])
    cells = lines(out / "grid" / "cells.jsonl")
    assert code == 1 and [c["status"] for c in cells] == ["skipped", "skipped"] and (out / "grid" / "DONE").read_text() == "failed\n"


def test_the_charge_follows_the_partition_and_the_time(made, monkeypatch):
    import time

    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpuH200x8-interactive")
    monkeypatch.setenv("GPUBENCH_JOB_START", str(time.time() - 600))
    job = train_run.Job(made["plan"])
    assert job.rate == 6.0 and job.charge(600) == 1.0 and 599 < job.seconds() < 605 and job.left() is None


def test_the_trial_plan_is_the_plan_with_fewer_steps():
    small = train_run.smoke_plan(PLAN)
    assert small["model"] == PLAN["model"] and small["tokenizer"] == PLAN["tokenizer"] and small["grid"]["cells"] == PLAN["grid"]["cells"]
    assert small["train"]["steps"] == 40 and small["stop"]["first_loss"] == PLAN["stop"]["first_loss"] and small["stop"]["loss_at_step"] is None
    assert PLAN["train"]["steps"] == 12000                                    # the plan itself is not touched


def test_the_32_bit_run_is_the_same_run_with_other_arithmetic(made, tmp_path):
    out = tmp_path / "out"
    assert train_run.main(["--plan", str(made["plan_file"]), "--gpu", "toy", "--tokens", str(made["tokens"]), "--out", str(out), "--device", "cpu",
                           "--does", "main", "--precision", "32-bit"]) == 0
    summary = json.loads((out / "main" / "summary.json").read_text())
    assert summary["precision"] == "32-bit" and not (out / "grid").exists()
    assert json.loads((out / "env.json").read_text())["plan"]["train"]["precision"] == "32-bit"


# ---------- the scripts ----------

def test_the_job_script_names_no_account_and_runs_the_stages_in_the_plan_s_order():
    job = (ROOT / "cluster" / "slurm" / "job_train.sbatch").read_text()
    setup = (ROOT / "cluster" / "slurm" / "setup_train.sh").read_text()
    assert "#SBATCH --gpus=1" in job and "#SBATCH --cpus-per-task=4" in job and "--account" not in re.sub(r"(?m)^#.*$", "", job)
    assert "DOES=${DOES:-main,grid}" in job and "gpubench.train_text" in job and "--smoke" in job and "HF_HUB_OFFLINE=1" in job
    assert "pip install" not in job and "pip install" not in setup and "uv " not in setup
    assert 'repo_type="dataset"' in setup and 'revision=data["revision"]' in setup and "token" not in setup.lower().replace("tokens", "")
    for script in ("job_train.sbatch", "setup_train.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "cluster" / "slurm" / script)]).returncode == 0
    assert subprocess.run([sys.executable, "-m", "gpubench.train_run", "--help"], capture_output=True, cwd=ROOT).returncode == 0


# ---------- the report ----------

def test_the_report_sets_the_records_against_the_plan(made, ran, tmp_path):
    import shutil

    from gpubench import train_report

    plan = made["plan"]
    assert plan["expected"] == PLAN["expected"]                       # the real list of expectations, with toy records
    raw = tmp_path / "raw"
    for job in ("a40", "a100", "a40-again", "a40-32bit"):
        shutil.copytree(ran["out"], raw / job)
    f = raw / "a100" / "main" / "summary.json"
    s = json.loads(f.read_text())
    s["final"]["loss"] += 0.5                                          # a card that ends somewhere else
    s["tok_s"] *= 2
    s["gpu_util_mean"], s["vram_peak_mib"] = 50.0, 4096
    f.write_text(json.dumps(s))
    f = raw / "a100" / "main" / "samples.json"
    samples = json.loads(f.read_text())
    samples[0]["tokens"][3] += 1
    f.write_text(json.dumps(samples))
    rep = train_report.report(raw, plan)
    assert rep["jobs"] == ["a40", "a100", "a40-again", "a40-32bit"] and "h200" not in rep["runs"]
    by = {(r["id"], r["card"]): r for r in rep["expected"]}
    assert by[("between_cards", "all")]["value"] == pytest.approx(0.5) and not by[("between_cards", "all")]["inside"]
    assert by[("again", "a40")]["value"] == 0 and by[("again", "a40")]["inside"] and by[("full_precision", "a40")]["value"] == 0
    assert by[("against_smaller", "a100")]["value"] == pytest.approx(2.0, abs=0.01) and by[("against_smaller", "a100")]["inside"]
    assert by[("memory", "a100")]["value"] == 4.0 and by[("busy", "a100")]["value"] == 50.0 and not by[("busy", "a100")]["inside"]
    assert ("busy", "a40") not in by and ("speed", "h200") not in by     # nothing measured, nothing judged
    assert rep["inside"] == sum(r["inside"] for r in rep["expected"]) and rep["misses"] == [r for r in rep["expected"] if not r["inside"]]
    assert {"mixed", "batch_16", "batch_256"} <= set(rep["not_measured"])            # the toy grid has none of these cells
    checks = {c["check"]: c for c in rep["checks"]}
    assert checks["the same first weights in every job"]["ok"] and checks["the same token file in every job"]["ok"]
    assert checks["the same order of the text in every job"]["ok"] and checks["number of weights"]["ok"] and checks["every run ended by itself"]["ok"]
    assert checks["the card was busy during the main run (90 % or more)"]["ok"] is False
    assert checks["the samples are read by a person"]["ok"] is None
    first = next(r for r in rep["samples"] if r["job"] == "a100")
    assert (first["same_from_start"], first["same_in_place"], first["tokens"]) == (3, 11, 12)
    assert all(r["same_in_place"] == r["tokens"] for r in rep["samples"] if r["job"] == "a40-again")
    assert rep["levels"][0]["a40"]["step"] == rep["levels"][0]["a100"]["step"] and rep["levels"][-1]["a40"]["step"] is None
    text = train_report.markdown(rep)
    assert "| Largest difference in that loss between two cards | all | 0 to 0.03 | 0.5 | **outside** |" in text
    assert "not reached" in text and "## The timed pieces" in text and "## Written samples against those of the A40 run" in text
    # a first weight that differs in one job is seen
    f = raw / "a40-again" / "main" / "summary.json"
    s = json.loads(f.read_text())
    s["first_weights_sha256"] = "0" * 64
    f.write_text(json.dumps(s))
    assert not {c["check"]: c for c in train_report.report(raw, plan)["checks"]}["the same first weights in every job"]["ok"]
    assert train_report.report(tmp_path / "nothing", plan)["jobs"] == []
