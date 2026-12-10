"""Measure fine-tuning on the machine this script is started on: time per step, training tokens per
second and peak memory of one model, for each way of fine-tuning in the plan.

    python -m gpubench.finetune --plan configs/plan_finetune.yaml --gpu a40 --out results/raw_finetune/a40

A stage is one method (lora, qlora or full) and loads the model once. A cell is one batch shape
(batch size x sequence length): a few untimed warm-up steps, then timed steps, each a complete
forward pass, backward pass and optimizer update on a fixed batch of text from data/corpus. Every
sequence is exactly `seq_len` tokens long, so a step trains on batch x seq_len tokens. A cell that
does not fit in memory is recorded as "oom" and the stage goes on with the next cell.

Under <out>/<model>__<method>/:

  steps.jsonl   one line per step (warm-up and timed): seconds, loss
  cells.jsonl   one line per cell: status, seconds per step, tokens per second, peak memory
  stage.json    model revision, method settings, trainable parameters, load time, exit status
  DONE          "ok" when the stage ran through (cells that do not fit are a result, not a failure)

and <out>/env.json and <out>/gpu_samples_<time>.csv.gz as for the serving benchmark. A finished
stage is not run again, so the command can be repeated.

Two guards keep a run on slow storage from using up a job's time limit without measuring anything:
--read-limit ends it if reading the weight files once takes too long (exit code 3), and --stall-limit
ends it if nothing moves for that long, after writing where every thread stood (exit code 1).

What is measured is the cost of a training step, not the quality of the result. The loss of every step
is recorded, but every step trains on different text, so the losses of one run do not show by
themselves that the steps train. Gradient checkpointing is off for every method.
"""
from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import signal
import statistics
import sys
import time
import traceback
from pathlib import Path

import yaml

from . import envinfo, prompts
from .gpumon import GpuMonitor
from .runner import append_jsonl, download_model, log

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("lora", "qlora", "full")


_READ: dict[str, dict] = {}     # model directories whose weight files this process has read once


def stage_dir(out: Path, plan: dict, method: str) -> Path:
    return out / f"{plan['model']}__{method}"


def stage_done(out: Path, plan: dict, method: str) -> bool:
    done = stage_dir(out, plan, method) / "DONE"
    return done.exists() and done.read_text().strip() == "ok"


class SlowStorage(SystemExit):
    """The model files could not be read in the time allowed. Ends the program with code 3."""

    def __init__(self, message: str):
        super().__init__(3)
        self.message = message


def alive(stall_s: float) -> None:
    """Called whenever the run has made progress. If the next call does not come within `stall_s` seconds,
    the program writes where every thread is standing and ends, so that a run that hangs costs minutes
    and not its whole time limit, and the log says where it hung. It also works while Python itself is
    stuck inside a library call."""
    if stall_s > 0:
        faulthandler.dump_traceback_later(stall_s, exit=True)


def read_once(model_path: str, limit_s: float = 0.0) -> dict:
    """Read the weight files from the first byte to the last, so that they are in the machine's memory
    before the model is loaded.

    Loading maps the files into memory and reads the pieces as they are touched, which is the slow way to
    read shared storage. Reading each file in order is the fast way. Done first, it also gives the reading
    its own line in the log and its own time limit: storage that is too slow ends the run here."""
    t0 = time.time()
    done = 0
    buf = bytearray(32 << 20)
    files = sorted(Path(model_path).rglob("*.safetensors")) + sorted(Path(model_path).rglob("*.bin"))
    for f in files:
        with f.open("rb", buffering=0) as fh:
            while n := fh.readinto(buf):
                done += n
                if limit_s and time.time() - t0 > limit_s:
                    raise SlowStorage(f"the weight files were not read in {limit_s:.0f} s "
                                      f"({done / 2**30:.1f} GiB read, {done / 2**20 / limit_s:.0f} MiB/s)")
    took = time.time() - t0
    return {"files": len(files), "gib": round(done / 2**30, 2), "seconds": round(took, 2),
            "mib_s": round(done / 2**20 / took) if took > 0.05 else None}


def free_gpu(device: str) -> None:
    """Give back what the last model held. A model is not always gone when the last name for it goes: its
    parts can hold on to each other, and Python only clears such rings from time to time. In the first
    A100 run the 4-bit model stayed on the card this way (5.4 GB) while the next method was measured."""
    gc.collect()
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()


def load_model(model_path: str, method: str, plan: dict, device: str):
    """The model prepared for `method`, and what was done to it."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, plan["dtype"])
    info: dict = {"dtype": plan["dtype"], "gradient_checkpointing": False}
    if method == "qlora":
        from transformers import BitsAndBytesConfig

        q = plan["qlora"]
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=q["quant_type"],
                                   bnb_4bit_use_double_quant=q["double_quant"], bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quant, dtype=dtype, device_map={"": device})
        info["quantization"] = dict(q, bits=4)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, device_map={"": device})
    model.config.use_cache = False          # no key/value cache during training
    if method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model

        if method == "qlora":
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        lo = plan["lora"]
        model = get_peft_model(model, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                                 target_modules=list(lo["target_modules"]), bias="none",
                                                 task_type="CAUSAL_LM"))
        info["lora"] = lo
    model.train()
    info["params_total"] = sum(p.numel() for p in model.parameters())
    info["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, info


def token_stream(tokenizer, n_tokens: int) -> list[int]:
    """The first `n_tokens` tokens of the corpus (the corpus repeated if it is too short)."""
    # verbose=False: the corpus is longer than the model's context, which is fine, it is cut into batches
    ids = tokenizer(prompts.corpus(), add_special_tokens=False, verbose=False)["input_ids"]
    while len(ids) < n_tokens:
        ids = ids + ids
    return ids[:n_tokens]


def run_cell(model, ids: list[int], cell: dict, plan: dict, device: str, sdir: Path, monitor: GpuMonitor, base: dict,
             stall_s: float = 0.0) -> dict:
    import torch

    batch, seq_len = cell["batch"], cell["seq_len"]
    steps = plan["warmup_steps"] + plan["timed_steps"]
    rec = {**base, "batch": batch, "seq_len": seq_len, "tokens_per_step": batch * seq_len,
           "warmup_steps": plan["warmup_steps"], "timed_steps": plan["timed_steps"]}
    cuda = device.startswith("cuda")
    opt = plan["optimizer"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = None
    times: list[float] = []
    losses: list[float] = []
    rows: list[dict] = []
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t_cell = time.time()
    try:
        optimizer = torch.optim.AdamW(params, lr=opt["lr"], weight_decay=opt["weight_decay"])
        for step in range(steps):
            alive(stall_s)
            # batch number `step` of this cell: consecutive windows of the token stream
            first = step * batch * seq_len
            x = torch.tensor([ids[first + i * seq_len: first + (i + 1) * seq_len] for i in range(batch)], device=device)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            value = loss.item()             # waits for the GPU
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            timed = step >= plan["warmup_steps"]
            rows.append({**base, "batch": batch, "seq_len": seq_len, "step": step, "timed": timed,
                         "seconds": round(dt, 5), "loss": round(value, 4)})
            if timed:
                times.append(dt)
                losses.append(value)
        rec["status"] = "ok"
    except torch.OutOfMemoryError as e:
        rec.update(status="oom", error=str(e).split("\n")[0][:300], steps_before_error=len(rows))
    except Exception as e:  # recorded, and the next cell still runs
        rec.update(status="failed", error=f"{type(e).__name__}: {e}"[:300], steps_before_error=len(rows))
        traceback.print_exc()
    finally:
        del optimizer
        model.zero_grad(set_to_none=True)
    t_end = time.time()
    append_jsonl(sdir / "steps.jsonl", rows)
    if times:
        med = statistics.median(times)
        rec.update(step_s_median=round(med, 5), step_s_mean=round(statistics.fmean(times), 5),
                   step_s_min=round(min(times), 5), step_s_max=round(max(times), 5),
                   train_tok_s=round(batch * seq_len / med, 2),
                   loss_first=round(losses[0], 4), loss_last=round(losses[-1], 4))
    if cuda:
        rec["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        rec["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        torch.cuda.empty_cache()
    rec.update(wall_s=round(t_end - t_cell, 2), **monitor.window(t_cell, t_end))
    append_jsonl(sdir / "cells.jsonl", [rec])
    shown = f"{rec['step_s_median']:.3f} s/step, {rec['train_tok_s']:.0f} tok/s" if times else rec.get("error", "")
    log(f"  batch {batch} x {seq_len} tokens: {rec['status']} {shown}")
    return rec


def run_stage(method: str, plan: dict, models: dict, gpu: str, out: Path, monitor: GpuMonitor, device: str,
              model_path: str | None = None, stall_s: float = 0.0, read_s: float = 0.0) -> None:
    import torch

    if stage_done(out, plan, method):
        log(f"stage {method}: already done")
        return
    sdir = stage_dir(out, plan, method)
    sdir.mkdir(parents=True, exist_ok=True)
    for name in ("steps.jsonl", "cells.jsonl", "DONE"):     # a stage that was cut off starts again
        (sdir / name).unlink(missing_ok=True)
    spec = models[plan["model"]]
    base = {"gpu": gpu, "model": plan["model"], "method": method}
    stage = {**base, "repo": spec.get("repo"), "revision": spec.get("revision"), "status": "failed"}
    log(f"stage {method}: loading {plan['model']}")
    alive(stall_s)
    model = None
    try:
        from transformers import AutoTokenizer

        path, download_s = (model_path, 0.0) if model_path else download_model(spec)
        if path not in _READ:
            alive(max(stall_s, read_s + 60) if stall_s else 0)     # this step has its own, longer limit
            _READ[path] = read_once(path, read_s)
            r = _READ[path]
            log(f"  weight files read once: {r['gib']} GiB in {r['seconds']:.0f} s"
                + (f" ({r['mib_s']} MiB/s)" if r["mib_s"] else ""))
            alive(stall_s)
        stage["read_once"] = _READ[path]
        tokenizer = AutoTokenizer.from_pretrained(path)
        log("  tokenizer ready")
        alive(stall_s)
        torch.manual_seed(plan["seed"])
        free_gpu(device)
        if device.startswith("cuda"):
            # what is on the card before this stage loads anything: has to be (close to) nothing
            stage["allocated_before_mib"] = round(torch.cuda.memory_allocated() / 2**20)
            if stage["allocated_before_mib"] > 64:
                log(f"  NOTE: {stage['allocated_before_mib']} MiB from an earlier stage are still on the card")
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model, info = load_model(path, method, plan, device)
        stage.update(info, download_s=round(download_s, 2), load_s=round(time.time() - t0, 2))
        if device.startswith("cuda"):
            stage["loaded_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20)
        log(f"  model ready in {stage['load_s']:.0f} s: {info['params_trainable']:,} of {info['params_total']:,} parameters are trained")
        alive(stall_s)
        steps = plan["warmup_steps"] + plan["timed_steps"]
        ids = token_stream(tokenizer, max(steps * c["batch"] * c["seq_len"] for c in plan["cells"]))
        cells = [run_cell(model, ids, c, plan, device, sdir, monitor, base, stall_s) for c in plan["cells"]]
        # a load that fits nowhere is a result; a stage in which nothing could even be tried is not
        stage["status"] = "ok" if any(c["status"] in ("ok", "oom") for c in cells) else "failed"
    except torch.OutOfMemoryError as e:
        # the model itself does not fit on this card with this method: that is the result of the stage
        stage.update(status="ok", fits=False, error=str(e).split("\n")[0][:300])
        append_jsonl(sdir / "cells.jsonl", [{**base, "batch": c["batch"], "seq_len": c["seq_len"],
                                             "tokens_per_step": c["batch"] * c["seq_len"], "status": "oom",
                                             "error": "the model did not fit when it was loaded"} for c in plan["cells"]])
        log(f"  the model does not fit: {stage['error']}")
    except Exception as e:
        stage["error"] = f"{type(e).__name__}: {e}"[:500]
        traceback.print_exc()
    finally:
        del model
        free_gpu(device)
    (sdir / "stage.json").write_text(json.dumps(stage, indent=1))
    (sdir / "DONE").write_text(stage["status"] + "\n")
    log(f"stage {method}: {stage['status']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--gpu", required=True, help="label stored with the results, e.g. a40, a100, h200")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=str(ROOT / "configs" / "models.yaml"))
    ap.add_argument("--device", default=None, help="default: cuda if there is one, else cpu")
    ap.add_argument("--model-path", default=None, help="a local model directory instead of the pinned download (tests)")
    ap.add_argument("--stall-limit", type=float, default=0.0, metavar="SECONDS",
                    help="end the run if nothing moves for this long, and write where it stood (0 = never)")
    ap.add_argument("--read-limit", type=float, default=0.0, metavar="SECONDS",
                    help="end the run if reading the weight files once takes longer than this (0 = no limit)")
    args = ap.parse_args(argv)

    alive(args.stall_limit)                 # from here on, also while the libraries are being read
    import torch

    plan = yaml.safe_load(Path(args.plan).read_text())
    models = yaml.safe_load(Path(args.models).read_text())["models"]
    methods = [s["method"] for s in plan["stages"]]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit(f"unknown method(s) in the plan: {unknown}; known: {METHODS}")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    earlier = json.loads((out / "env.json").read_text()) if (out / "env.json").exists() else {}
    env = {"gpu_label": args.gpu, "plan": plan, "device": device, "started_utc": earlier.get("started_utc", now),
           "invocations": earlier.get("invocations", 0) + 1, **envinfo.collect()}
    env["calls"] = earlier.get("calls", []) + [{"started_utc": now, "gpu": env.get("gpu"), "host": env.get("host")}]
    (out / "env.json").write_text(json.dumps(env, indent=1))
    log(f"plan {plan['name']} on {args.gpu} ({device}): methods {', '.join(methods)}")

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    monitor = GpuMonitor().start()
    try:
        for method in methods:
            run_stage(method, plan, models, args.gpu, out, monitor, device, args.model_path,
                      args.stall_limit, args.read_limit)
    except SlowStorage as e:
        log(f"STOPPED: {e.message}")
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        monitor.stop()
        monitor.dump(out / f"gpu_samples_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.csv.gz")
    env["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env["calls"][-1]["finished_utc"] = env["finished_utc"]
    (out / "env.json").write_text(json.dumps(env, indent=1))
    left = [m for m in methods if not stage_done(out, plan, m)]
    if left:
        log("not finished: " + ", ".join(left))
    else:
        (out / "COMPLETE").write_text(env["finished_utc"] + "\n")
        log("all stages finished")


if __name__ == "__main__":
    main()
