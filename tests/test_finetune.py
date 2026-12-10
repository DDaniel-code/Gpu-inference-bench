"""The fine-tuning measurement, with a tiny randomly initialised model on the CPU. No weights are
downloaded. Skipped when torch / transformers / peft are not installed."""
import json

import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from gpubench import finetune, prompts  # noqa: E402

PLAN = {
    "name": "finetune-test", "model": "tiny", "dtype": "float32", "seed": 0, "warmup_steps": 1, "timed_steps": 4,
    "optimizer": {"name": "adamw", "lr": 3.0e-3, "weight_decay": 0.0},
    "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
    "qlora": {"quant_type": "nf4", "double_quant": True},
    "stages": [{"method": "lora"}, {"method": "full"}],
    "cells": [{"batch": 1, "seq_len": 16}, {"batch": 3, "seq_len": 32}],
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A saved two-layer model and its tokenizer, plus plan and model files that point at it."""
    d = tmp_path_factory.mktemp("tiny")
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([prompts.corpus()[:200_000]], trainers.WordLevelTrainer(vocab_size=500, special_tokens=["<unk>", "<pad>"]))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=tokenizer.vocab_size + 8, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(d / "model")
    tokenizer.save_pretrained(d / "model")
    (d / "plan.yaml").write_text(yaml.safe_dump(PLAN))
    (d / "models.yaml").write_text(yaml.safe_dump({"models": {"tiny": {"repo": "local/tiny", "revision": "none"}}}))
    return d


def run(tiny, out, plan="plan.yaml"):
    finetune.main(["--plan", str(tiny / plan), "--gpu", "cpu", "--out", str(out), "--models", str(tiny / "models.yaml"),
                   "--device", "cpu", "--model-path", str(tiny / "model")])


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def result(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    run(tiny, out)
    return out


def test_every_cell_is_timed(result):
    assert (result / "COMPLETE").exists()
    for method in ("lora", "full"):
        sdir = result / f"tiny__{method}"
        assert (sdir / "DONE").read_text().strip() == "ok"
        cells = read(sdir / "cells.jsonl")
        assert [(c["batch"], c["seq_len"], c["status"]) for c in cells] == [(1, 16, "ok"), (3, 32, "ok")]
        steps = read(sdir / "steps.jsonl")
        assert len(steps) == 2 * (PLAN["warmup_steps"] + PLAN["timed_steps"])
        assert sum(s["timed"] for s in steps) == 2 * PLAN["timed_steps"]
        for c in cells:
            assert c["tokens_per_step"] == c["batch"] * c["seq_len"]
            assert c["step_s_min"] <= c["step_s_median"] <= c["step_s_max"]
            assert c["train_tok_s"] == pytest.approx(c["tokens_per_step"] / c["step_s_median"], rel=0.02)   # rounding of a 2 ms step


def test_lora_trains_a_small_part_and_full_trains_everything(result):
    lora = json.loads((result / "tiny__lora" / "stage.json").read_text())
    full = json.loads((result / "tiny__full" / "stage.json").read_text())
    assert 0 < lora["params_trainable"] < 0.1 * lora["params_total"]
    assert full["params_trainable"] == full["params_total"]
    assert lora["params_total"] == full["params_total"] + lora["params_trainable"]


def test_the_steps_really_train(result):
    # with every weight trained the loss of a random model falls within a few steps
    steps = [s for s in read(result / "tiny__full" / "steps.jsonl") if s["batch"] == 3]
    assert steps[-1]["loss"] < steps[0]["loss"]


def test_a_finished_stage_is_not_run_again(tiny, result):
    before = (result / "tiny__lora" / "cells.jsonl").read_text()
    run(tiny, result)
    assert (result / "tiny__lora" / "cells.jsonl").read_text() == before
    assert json.loads((result / "env.json").read_text())["invocations"] == 2


def test_a_cell_that_does_not_fit_is_recorded_and_the_next_one_runs(tiny, tmp_path, monkeypatch):
    real = finetune.load_model

    def load(path, method, plan, device):
        model, info = real(path, method, plan, device)
        forward = model.forward

        def picky(input_ids=None, **kw):
            if input_ids.shape[0] == 3:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB.")
            return forward(input_ids=input_ids, **kw)

        model.forward = picky
        return model, info

    monkeypatch.setattr(finetune, "load_model", load)
    plan = dict(PLAN, stages=[{"method": "full"}], cells=[{"batch": 3, "seq_len": 16}, {"batch": 1, "seq_len": 16}])
    (tiny / "plan_oom.yaml").write_text(yaml.safe_dump(plan))
    run(tiny, tmp_path, "plan_oom.yaml")
    cells = read(tmp_path / "tiny__full" / "cells.jsonl")
    assert [c["status"] for c in cells] == ["oom", "ok"]
    assert "out of memory" in cells[0]["error"] and "train_tok_s" not in cells[0]
    assert (tmp_path / "tiny__full" / "DONE").read_text().strip() == "ok"


def test_a_model_that_does_not_fit_at_all_is_a_result(tiny, tmp_path, monkeypatch):
    def load(path, method, plan, device):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 14.00 GiB.")

    monkeypatch.setattr(finetune, "load_model", load)
    plan = dict(PLAN, stages=[{"method": "full"}])
    (tiny / "plan_nofit.yaml").write_text(yaml.safe_dump(plan))
    run(tiny, tmp_path, "plan_nofit.yaml")
    stage = json.loads((tmp_path / "tiny__full" / "stage.json").read_text())
    assert stage["status"] == "ok" and stage["fits"] is False
    assert [c["status"] for c in read(tmp_path / "tiny__full" / "cells.jsonl")] == ["oom", "oom"]


def test_unknown_method_is_refused(tiny, tmp_path):
    (tiny / "plan_bad.yaml").write_text(yaml.safe_dump(dict(PLAN, stages=[{"method": "prefix"}])))
    with pytest.raises(SystemExit):
        run(tiny, tmp_path, "plan_bad.yaml")


def test_qlora_stage_on_the_cpu_if_the_quantisation_library_allows_it(tiny, tmp_path):
    """4-bit loading needs bitsandbytes, which may refuse to work without a GPU; then only the GPU run shows it."""
    pytest.importorskip("bitsandbytes")
    (tiny / "plan_qlora.yaml").write_text(yaml.safe_dump(dict(PLAN, stages=[{"method": "qlora"}], cells=PLAN["cells"][:1])))
    run(tiny, tmp_path, "plan_qlora.yaml")
    stage = json.loads((tmp_path / "tiny__qlora" / "stage.json").read_text())
    if stage["status"] != "ok":
        pytest.skip(f"4-bit loading does not work on this machine: {stage.get('error')}")
    assert stage["quantization"]["bits"] == 4
    assert read(tmp_path / "tiny__qlora" / "cells.jsonl")[0]["status"] == "ok"


# ---------- slow storage ----------

def test_the_weight_files_are_read_once_before_loading(tiny, result):
    lora = json.loads((result / "tiny__lora" / "stage.json").read_text())
    full = json.loads((result / "tiny__full" / "stage.json").read_text())
    size = sum(f.stat().st_size for f in (tiny / "model").glob("*.safetensors"))
    assert lora["read_once"]["files"] >= 1 and lora["read_once"]["gib"] == round(size / 2**30, 2)
    assert full["read_once"] == lora["read_once"]               # read once for the whole run, not once per method


def test_reading_that_takes_too_long_is_slow_storage(tiny, monkeypatch):
    import types

    clock = iter(range(0, 10_000, 10))                          # every look at the clock is 10 s later
    monkeypatch.setattr(finetune, "time", types.SimpleNamespace(time=lambda: next(clock)))
    with pytest.raises(finetune.SlowStorage) as e:
        finetune.read_once(str(tiny / "model"), limit_s=5)
    assert e.value.code == 3 and "not read in 5 s" in e.value.message
    assert finetune.read_once(str(tiny / "model"), limit_s=0)["files"] >= 1      # no limit: it just reads


def test_slow_storage_ends_the_run_and_leaves_the_stage_to_be_run_again(tiny, tmp_path, monkeypatch, capsys):
    def too_slow(path, limit_s=0.0):
        raise finetune.SlowStorage("the weight files were not read in 1 s (0.0 GiB read, 0 MiB/s)")

    monkeypatch.setattr(finetune, "_READ", {})
    monkeypatch.setattr(finetune, "read_once", too_slow)
    with pytest.raises(SystemExit) as e:
        finetune.main(["--plan", str(tiny / "plan.yaml"), "--gpu", "cpu", "--out", str(tmp_path), "--models", str(tiny / "models.yaml"),
                       "--device", "cpu", "--model-path", str(tiny / "model"), "--read-limit", "1"])
    assert e.value.code == 3
    assert "STOPPED: the weight files were not read" in capsys.readouterr().out
    assert not (tmp_path / "tiny__lora" / "DONE").exists() and not (tmp_path / "COMPLETE").exists()


def test_the_stall_guard_is_set_again_at_every_step_and_taken_off_at_the_end(tiny, tmp_path, monkeypatch):
    calls = []

    class Guard:
        @staticmethod
        def dump_traceback_later(seconds, exit=False):
            calls.append((seconds, exit))

        @staticmethod
        def cancel_dump_traceback_later():
            calls.append("off")

    monkeypatch.setattr(finetune, "faulthandler", Guard)
    finetune.main(["--plan", str(tiny / "plan.yaml"), "--gpu", "cpu", "--out", str(tmp_path), "--models", str(tiny / "models.yaml"),
                   "--device", "cpu", "--model-path", str(tiny / "model"), "--stall-limit", "300"])
    steps = len(PLAN["stages"]) * len(PLAN["cells"]) * (PLAN["warmup_steps"] + PLAN["timed_steps"])
    assert calls[-1] == "off" and calls.count("off") == 1
    assert len(calls) - 1 >= steps and all(c == (300.0, True) for c in calls[:-1])


def test_without_a_stall_limit_no_guard_is_set(monkeypatch):
    monkeypatch.setattr(finetune.faulthandler, "dump_traceback_later", lambda *a, **k: pytest.fail("guard set"))
    finetune.alive(0)


def test_a_model_whose_parts_hold_on_to_each_other_is_gone_after_its_stage(tiny, tmp_path, monkeypatch):
    """The 4-bit model stayed on the card after its stage in the first A100 run. Without the garbage collector
    running by itself, a model that refers to itself must still be gone when its stage ends."""
    import gc
    import weakref

    real, seen = finetune.load_model, []

    def load(path, method, plan, device):
        model, info = real(path, method, plan, device)
        model.__dict__["ring"] = [model]
        seen.append(weakref.ref(model))
        return model, info

    monkeypatch.setattr(finetune, "load_model", load)
    gc.collect()
    gc.disable()
    try:
        run(tiny, tmp_path)
        assert len(seen) == 2 and all(ref() is None for ref in seen)
    finally:
        gc.enable()
