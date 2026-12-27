"""Train the small GPT of docs/PLAN_TRAIN.md on the machine this is started on, and time it.

    python -m gpubench.train_run --plan configs/plan_train.yaml --gpu a40 --tokens DIR --out DIR
    python -m gpubench.train_run ... --does main --precision 32-bit        # the main run with 32-bit arithmetic
    python -m gpubench.train_run ... --smoke                               # a few steps of everything, to try the code on a card

--tokens is the directory that gpubench/train_text.py wrote. Two stages, in this order:

main   The run of the plan: the same pieces of text in the same order from the same first weights,
       to the end of the plan's budget. Under <out>/main/:
         steps.jsonl      one line per step: loss, learning rate, seconds, size of the gradient
         evals.jsonl      one line per evaluation: held-out loss, and the time and tokens up to it
         samples.json     what the model writes after the plan's openings
         summary.json     checksums, speed, memory, the card, the levels of loss reached, exit status
         last_weights.pt  the weights after the last step (they stay on the machine)
         DONE             "ok", "stopped" (a stop rule of the plan) or "failed"
grid   The plan's short timed pieces, each from the same first weights and the same first pieces of
       text. Under <out>/grid/: steps.jsonl, cells.jsonl (one line per cell), DONE.

and <out>/env.json and <out>/gpu_samples_<time>.csv.gz as in the other modules. A stage that is
done is not run again.

The seconds of a step are everything the step needs: cutting its sequences out of the text on the
card, the forward and backward pass, the update, and waiting for the card to finish. Evaluations,
samples and saving are timed apart. The first step of a compiled model includes the compiling.

The run ends with code 3 when a stop rule of the plan applies (the first loss is not that of a model
that knows nothing, a loss is not a number, the held-out loss is still high at the step the plan
names, the token file cannot be read in time or is not the one the tokenizer step made), and with
code 1 when nothing has moved for --stall-limit seconds.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import faulthandler
import gc
import hashlib
import json
import math
import os
import signal
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import envinfo, train
from .gpumon import GpuMonitor
from .runner import append_jsonl, log


class Stop(SystemExit):
    """A stop rule of the plan applies. Ends the program with code 3."""

    def __init__(self, message: str):
        super().__init__(3)
        self.message = message


def alive(stall_s: float) -> None:
    """Called whenever the run has moved. If the next call does not come within `stall_s` seconds, the
    program writes where every thread stands and ends."""
    if stall_s > 0:
        faulthandler.dump_traceback_later(stall_s, exit=True)


def read_tokens(path: Path, limit_s: float = 0.0) -> tuple[np.ndarray, str, float]:
    """A token file, whole, in memory: the tokens, the checksum of the file, the seconds it took."""
    t0 = time.time()
    digest = hashlib.sha256()
    data = bytearray(path.stat().st_size)
    view, done = memoryview(data), 0
    with path.open("rb", buffering=0) as f:
        while n := f.readinto(view[done:done + (32 << 20)]):
            digest.update(view[done:done + n])
            done += n
            if limit_s and time.time() - t0 > limit_s:
                raise Stop(f"{path.name} was not read in {limit_s:.0f} s ({done / 2**20:.0f} MiB read)")
    return np.frombuffer(data, dtype="<u2"), digest.hexdigest(), time.time() - t0


def on_device(tokens: np.ndarray, device: str):
    """The tokens on the card, two bytes each. A token is under 32,768, so it fits a signed number."""
    import torch

    assert int(tokens.max()) < 2**15
    return torch.from_numpy(tokens.view(np.int16)).to(device)


def sequences(data, pieces: np.ndarray, offsets, context: int):
    """The pieces with these numbers as input and target: the target is the input moved on by one token."""
    import torch

    first = torch.from_numpy(np.ascontiguousarray(pieces, dtype=np.int64)).to(data.device) * context
    block = data[first[:, None] + offsets].long()
    return block[:, :-1], block[:, 1:]


def arithmetic(precision: str, device: str):
    """What the forward pass runs under: 16-bit numbers inside the model for "mixed", nothing for "32-bit"."""
    import torch

    if precision == "mixed":
        return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16)
    if precision != "32-bit":
        raise ValueError(f"unknown precision {precision!r}")
    return contextlib.nullcontext()


def make_optimizer(model, plan: dict, device: str):
    """AdamW as the plan names it. Weight decay is for tables and matrices, not for biases and normalisations."""
    import torch

    o = plan["train"]["optimizer"]
    assert o["name"] == "adamw"
    decayed = [p for p in model.parameters() if p.dim() >= 2]
    plain = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decayed, "weight_decay": o["weight_decay"]}, {"params": plain, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], fused=device.startswith("cuda"))


def wait(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def free(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()


def out_of_memory(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def one_step(forward, model, optimizer, data, pieces, offsets, plan: dict, step: int, precision: str, device: str) -> dict:
    """One training step, timed from cutting the sequences to the card being done."""
    import torch

    rate = train.learning_rate(step, plan)
    for group in optimizer.param_groups:
        group["lr"] = rate
    wait(device)
    t0 = time.perf_counter()
    x, y = sequences(data, pieces, offsets, plan["model"]["context"])
    with arithmetic(precision, device):
        _, loss = forward(x, y)
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(model.parameters(), plan["train"]["clip_grad_norm"])
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    value, size = loss.item(), size.item()          # waits for the card
    wait(device)
    return {"step": step + 1, "loss": round(value, 5), "lr": round(rate, 9), "seconds": round(time.perf_counter() - t0, 5),
            "grad_norm": round(size, 4) if math.isfinite(size) else None}


def evaluate(model, valid, offsets, plan: dict, batches: int | None, precision: str, device: str) -> tuple[float, int]:
    """Mean loss per token on the first `batches` batches of the held-out text, or on every full piece of it."""
    import torch

    context, batch = plan["model"]["context"], plan["train"]["batch"]
    pieces = (len(valid) - 1) // context
    use = pieces if batches is None else batches * batch
    if use > pieces:
        raise Stop(f"the held-out text has {pieces:,} pieces and an evaluation reads {use:,}")
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for first in range(0, use, batch):
            x, y = sequences(valid, np.arange(first, min(first + batch, use)), offsets, context)
            with arithmetic(precision, device):
                _, loss = model(x, y)
            total += loss.item() * y.numel()
            count += y.numel()
    model.train()
    return total / count, count


def write_samples(model, tokenizer, plan: dict, device: str) -> list[dict]:
    """Continue every opening of the plan, each way the plan names. The arithmetic is 32-bit, and the
    random numbers are drawn on the processor, so that two runs differ only where their weights do."""
    import torch

    s, context = plan["samples"], plan["model"]["context"]
    end = tokenizer.token_to_id(plan["tokenizer"]["end_of_story"])
    out = []
    model.eval()
    with torch.no_grad():
        for k, opening in enumerate(s["prompts"]):
            start = [end] + tokenizer.encode(opening).ids             # a story begins after the end of another
            for way in s["ways"]:
                greedy = way == "greedy"
                numbers = None if greedy else np.random.Generator(np.random.PCG64([way["seed"], k]))
                ids = list(start)
                for _ in range(s["new_tokens"]):
                    scores = model(torch.tensor([ids[-context:]], device=device))[0][0, -1].float().cpu().numpy().astype(np.float64)
                    if greedy:
                        ids.append(int(scores.argmax()))
                    else:
                        chance = np.exp((scores - scores.max()) / way["temperature"])
                        ids.append(int(min(np.searchsorted(np.cumsum(chance / chance.sum()), numbers.random()), len(chance) - 1)))
                new = ids[len(start):]
                out.append({"opening": k, "opening_text": opening,
                            "way": "greedy" if greedy else f"temperature {way['temperature']:g}, seed {way['seed']}",
                            "tokens": new, "text": tokenizer.decode(new, skip_special_tokens=False),
                            "story_ended_at": new.index(end) if end in new else None})
    model.train()
    return out


def checksum(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def new_model(plan: dict, compiled: bool, device: str):
    """The model with the plan's first weights on the device: the module, what a step calls, the checksum."""
    import torch

    torch.manual_seed(plan.get("seed", 0))
    model = train.build_model(plan)
    first = train.first_weights(model, plan)
    model.to(device)
    if compiled:
        torch.compiler.reset()                       # every compiled model compiles for itself
    return model, (torch.compile(model) if compiled else model), first


class Job:
    """What one call knows about the job it runs in: when it started, when it must end, what an hour costs."""

    def __init__(self, plan: dict):
        self.started = float(os.environ.get("GPUBENCH_JOB_START") or time.time())
        end = os.environ.get("GPUBENCH_JOB_END") or ""
        self.end = float(end) if end.strip() else None
        self.partition = os.environ.get("SLURM_JOB_PARTITION") or None
        self.rate = plan.get("rates", {}).get(self.partition)

    def seconds(self) -> float:
        return time.time() - self.started

    def charge(self, seconds: float) -> float | None:
        return round(seconds / 3600 * self.rate, 4) if self.rate is not None else None

    def left(self) -> float | None:
        return self.end - time.time() if self.end is not None else None


def load_text(plan: dict, tokens: Path, device: str, read_s: float, stall_s: float) -> dict:
    """Both token files on the device, checked against what the tokenizer step wrote down."""
    from tokenizers import Tokenizer

    meta = json.loads((tokens / "tokens.json").read_text())
    text: dict = {"meta": meta, "tokenizer": Tokenizer.from_file(str(tokens / "tokenizer.json"))}
    for split in ("train", "valid"):
        alive(max(stall_s, read_s + 60) if stall_s else 0)
        array, digest, seconds = read_tokens(tokens / f"{split}.bin", read_s)
        if digest != meta[split]["sha256"] or len(array) != meta[split]["tokens"]:
            raise Stop(f"{split}.bin is not the file the tokenizer step made (checksum or length differs)")
        text[split], text[f"{split}_n"], text[f"{split}_read_s"] = on_device(array, device), len(array), round(seconds, 2)
        log(f"  {split}: {len(array):,} tokens read in {seconds:.1f} s")
    alive(stall_s)
    return text


def run_main(plan: dict, gpu: str, out: Path, text: dict, device: str, monitor: GpuMonitor, job: Job, stall_s: float) -> str:
    import torch

    sdir = out / "main"
    if (sdir / "DONE").exists() and (sdir / "DONE").read_text().strip() == "ok":
        log("main: already done")
        return "ok"
    sdir.mkdir(parents=True, exist_ok=True)
    for name in ("steps.jsonl", "evals.jsonl", "samples.json", "summary.json", "last_weights.pt", "DONE"):
        (sdir / name).unlink(missing_ok=True)
    t, m, e = plan["train"], plan["model"], plan["eval"]
    cuda, context, batch, steps, precision = device.startswith("cuda"), m["context"], t["batch"], t["steps"], t["precision"]
    b, meta = train.budget(plan), text["meta"]
    summary: dict = {"gpu": gpu, "status": "failed", "precision": precision, "compiled": bool(t["compile"]), "batch": batch,
                     "context": context, "steps_planned": steps, "tokens_per_step": b["tokens_per_step"],
                     "float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "weight_decay_on": "tables and matrices", "partition": job.partition, "su_per_hour": job.rate,
                     "tokens_file_sha256": meta["train"]["sha256"], "held_out_file_sha256": meta["valid"]["sha256"],
                     "tokenizer_sha256": meta["tokenizer"]["sha256"], "train_tokens": text["train_n"],
                     "held_out_tokens": text["valid_n"], "read_s": {s: text[f"{s}_read_s"] for s in ("train", "valid")}}
    rows: list[dict] = []
    evals: list[dict] = []
    seconds: list[float] = []
    model = forward = optimizer = None
    t_stage = time.time()
    state = {"train_s": 0.0, "since_eval_s": 0.0, "steps": 0, "t_first": None, "t_last": None}
    log(f"main: {steps:,} steps of {batch} x {context} tokens, {precision}, {'compiled' if t['compile'] else 'not compiled'}")
    try:
        if text["train_n"] < b["tokens"] + 1:
            raise Stop(f"the token file has {text['train_n']:,} tokens and the run reads {b['tokens'] + 1:,}")
        order = train.window_order(text["train_n"], context, plan["seed"])
        summary["order_sha256"] = checksum(order.astype("<i8"))
        model, forward, summary["first_weights_sha256"] = new_model(plan, t["compile"], device)
        summary["weights"] = sum(p.numel() for p in model.parameters())
        if summary["weights"] != train.parameters(plan)["all"]:
            raise Stop(f"the model has {summary['weights']:,} weights, the plan counts {train.parameters(plan)['all']:,}")
        optimizer = make_optimizer(model, plan, device)
        offsets = torch.arange(context + 1, device=device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        low, high = plan["stop"]["first_loss"]
        late = plan["stop"].get("loss_at_step")
        state["t_first"] = time.time()
        for step in range(steps):
            alive(stall_s)
            row = one_step(forward, model, optimizer, text["train"], train.batch_windows(order, step, batch), offsets,
                           plan, step, precision, device)
            rows.append(row)
            seconds.append(row["seconds"])
            state["train_s"] += row["seconds"]
            state["since_eval_s"] += row["seconds"]
            state["steps"] = step + 1
            state["t_last"] = time.time()
            if not math.isfinite(row["loss"]):
                raise Stop(f"the loss of step {step + 1} is not a number")
            if step == 0:
                summary["first_loss"] = row["loss"]
                log(f"  step 1: loss {row['loss']:.3f}, {row['seconds']:.1f} s")
                if not low <= row["loss"] <= high:
                    raise Stop(f"the loss of the first step is {row['loss']:.3f}, outside {low} to {high}")
            if (step + 1) % e["every_steps"] == 0:
                append_jsonl(sdir / "steps.jsonl", rows)
                rows = []
                t0 = time.time()
                loss, count = evaluate(model, text["valid"], offsets, plan, e["batches"], precision, device)
                wait(device)
                took = job.seconds()
                evals.append({"step": step + 1, "tokens": (step + 1) * b["tokens_per_step"], "loss": round(loss, 5),
                              "held_out_tokens": count, "eval_s": round(time.time() - t0, 2),
                              "train_s": round(state["train_s"], 2), "run_s": round(time.time() - t_stage, 2),
                              "job_s": round(took, 1), "su": job.charge(took),
                              "tok_s": round(e["every_steps"] * b["tokens_per_step"] / state["since_eval_s"])})
                append_jsonl(sdir / "evals.jsonl", evals[-1:])
                state["since_eval_s"] = 0.0
                log(f"  step {step + 1:,}: held-out loss {loss:.3f}, {evals[-1]['tok_s']:,} tokens/s, {state['train_s'] / 60:.1f} min of training")
                if not math.isfinite(loss):
                    raise Stop(f"the held-out loss at step {step + 1} is not a number")
                if late and step + 1 == late["step"] and loss >= late["above"]:
                    raise Stop(f"the held-out loss at step {step + 1} is {loss:.3f}, not under {late['above']}")
        alive(stall_s)
        if cuda:
            summary["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            summary["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        t0 = time.time()
        whole, count = evaluate(model, text["valid"], offsets, plan, None, precision, device)
        alive(stall_s)
        plain, _ = evaluate(model, text["valid"], offsets, plan, None, "32-bit", device)
        per_token = meta["valid"]["characters"] / meta["valid"]["tokens"]
        summary["final"] = {"loss": round(whole, 5), "loss_32bit": round(plain, 5), "held_out_tokens": count,
                            "characters_per_token": round(per_token, 4), "loss_per_character": round(whole / per_token, 5),
                            "eval_s": round(time.time() - t0, 2)}
        log(f"  whole held-out text: loss {whole:.4f} ({plain:.4f} with 32-bit arithmetic)")
        alive(stall_s)
        t0 = time.time()
        (sdir / "samples.json").write_text(json.dumps(write_samples(model, text["tokenizer"], plan, device), indent=1, ensure_ascii=False))
        summary["samples_s"] = round(time.time() - t0, 2)
        alive(stall_s)
        t0 = time.time()
        torch.save(model.state_dict(), sdir / "last_weights.pt")
        last = hashlib.sha256()
        for name, weight in model.state_dict().items():
            last.update(name.encode())
            last.update(weight.detach().cpu().numpy().tobytes())
        summary.update(last_weights_sha256=last.hexdigest(), save_s=round(time.time() - t0, 2), status="ok")
    except Stop as stop:
        summary.update(status="stopped", stopped=stop.message)
        raise
    except SystemExit as stop:                      # the job's time is up
        summary.update(status="cut off", error=f"exit {stop.code}")
        raise
    except Exception as error:
        summary.update(status="oom" if out_of_memory(error) else "failed", error=f"{type(error).__name__}: {error}"[:500])
        traceback.print_exc()
    finally:
        append_jsonl(sdir / "steps.jsonl", rows)
        done = state["steps"]
        summary.update(steps=done, tokens=done * b["tokens_per_step"], train_s=round(state["train_s"], 2),
                       stage_s=round(time.time() - t_stage, 2), job_s=round(job.seconds(), 1), su=job.charge(job.seconds()),
                       evaluations=len(evals), eval_s=round(sum(x["eval_s"] for x in evals), 2))
        if seconds:
            middle = statistics.median(seconds)
            summary.update(first_step_s=seconds[0], step_s_median=round(middle, 5), step_s_max=max(seconds),
                           tok_s=round(done * b["tokens_per_step"] / state["train_s"]),
                           tok_s_median_step=round(b["tokens_per_step"] / middle),
                           compile_s=round(seconds[0] - middle, 2) if t["compile"] else None)
        if state["t_first"] and state["t_last"]:
            summary.update(monitor.window(state["t_first"], state["t_last"]))
        summary["levels"] = []
        for level in e["levels"]:
            hit = train.first_reached(evals, level)
            summary["levels"].append({"level": level, **({k: hit[k] for k in ("step", "tokens", "train_s", "job_s", "su")} if hit else {"step": None})})
        (sdir / "summary.json").write_text(json.dumps(summary, indent=1))
        (sdir / "DONE").write_text(summary["status"] + "\n")
        del model, forward, optimizer
        free(device)
    shown = f", {summary['tok_s']:,} tokens/s over the run" if "tok_s" in summary else ""
    log(f"main: {summary['status']}{shown}")
    return summary["status"]


def run_cell(k: int, cell: dict, plan: dict, gpu: str, sdir: Path, text: dict, order: np.ndarray, device: str,
             monitor: GpuMonitor, job: Job, stall_s: float) -> dict:
    import torch

    g, context = plan["grid"], plan["model"]["context"]
    batch, precision, cuda = cell["batch"], cell["precision"], device.startswith("cuda")
    rec = {"gpu": gpu, "cell": k, "precision": precision, "compiled": bool(cell["compile"]), "batch": batch,
           "tokens_per_step": batch * context, "warmup_steps": g["warmup_steps"], "timed_steps": g["timed_steps"]}
    left = job.left()
    if left is not None and left < g["min_left_minutes"] * 60:
        rec.update(status="skipped", error=f"{left / 60:.0f} min of the job were left")
        append_jsonl(sdir / "cells.jsonl", [rec])
        log(f"  cell {k}: skipped, {left / 60:.0f} min of the job left")
        return rec
    rows: list[dict] = []
    model = forward = optimizer = None
    free(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t_cell, t_timed = time.time(), None
    try:
        model, forward, rec["first_weights_sha256"] = new_model(plan, cell["compile"], device)
        optimizer = make_optimizer(model, plan, device)
        offsets = torch.arange(context + 1, device=device)
        for step in range(g["warmup_steps"] + g["timed_steps"]):
            alive(stall_s)
            if step == g["warmup_steps"]:
                t_timed = time.time()
            row = one_step(forward, model, optimizer, text["train"], train.batch_windows(order, step, batch), offsets,
                           plan, step, precision, device)
            rows.append({"cell": k, "timed": step >= g["warmup_steps"], **row})
        rec["status"] = "ok"
    except Exception as error:  # recorded, and the next cell still runs
        rec.update(status="oom" if out_of_memory(error) else "failed", error=f"{type(error).__name__}: {error}".split("\n")[0][:300],
                   steps_before_error=len(rows))
        if rec["status"] == "failed":
            traceback.print_exc()
    finally:
        del model, forward, optimizer
    t_end = time.time()
    append_jsonl(sdir / "steps.jsonl", rows)
    timed = [r["seconds"] for r in rows if r["timed"]]
    if timed:
        middle = statistics.median(timed)
        warm = [r["seconds"] for r in rows if not r["timed"]]
        rec.update(step_s_median=round(middle, 5), step_s_mean=round(statistics.fmean(timed), 5), step_s_min=min(timed),
                   step_s_max=max(timed), tok_s=round(batch * context / middle), first_step_s=rows[0]["seconds"],
                   warmup_s=round(sum(warm), 2), compile_s=round(rows[0]["seconds"] - middle, 2) if cell["compile"] else None,
                   loss_first=rows[0]["loss"], loss_last=rows[-1]["loss"])
    if cuda:
        rec["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        rec["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    free(device)
    rec.update(wall_s=round(t_end - t_cell, 2), **monitor.window(t_timed or t_cell, t_end))
    append_jsonl(sdir / "cells.jsonl", [rec])
    shown = f"{rec['step_s_median'] * 1000:.1f} ms a step, {rec['tok_s']:,} tokens/s" if timed else rec.get("error", "")
    log(f"  cell {k} ({precision}, {'compiled' if cell['compile'] else 'not compiled'}, {batch} sequences): {rec['status']} {shown}")
    return rec


def run_grid(plan: dict, gpu: str, out: Path, text: dict, device: str, monitor: GpuMonitor, job: Job, stall_s: float) -> str:
    sdir = out / "grid"
    if (sdir / "DONE").exists() and (sdir / "DONE").read_text().strip() == "ok":
        log("grid: already done")
        return "ok"
    sdir.mkdir(parents=True, exist_ok=True)
    for name in ("steps.jsonl", "cells.jsonl", "DONE"):
        (sdir / name).unlink(missing_ok=True)
    order = train.window_order(text["train_n"], plan["model"]["context"], plan["seed"])
    log(f"grid: {len(plan['grid']['cells'])} cells of {plan['grid']['warmup_steps']} + {plan['grid']['timed_steps']} steps")
    cells = [run_cell(k, cell, plan, gpu, sdir, text, order, device, monitor, job, stall_s) for k, cell in enumerate(plan["grid"]["cells"])]
    status = "ok" if all(c["status"] in ("ok", "oom") for c in cells) else ("partial" if any(c["status"] == "ok" for c in cells) else "failed")
    (sdir / "DONE").write_text(status + "\n")
    log(f"grid: {status}")
    return status


def smoke_plan(plan: dict) -> dict:
    """The plan cut down to a few steps of everything: for trying the code on a card, not for measuring."""
    small = copy.deepcopy(plan)
    small["train"]["steps"] = 40
    small["eval"].update(every_steps=20, batches=2)
    small["samples"]["new_tokens"] = 20
    small["grid"].update(warmup_steps=3, timed_steps=5)
    small["stop"]["loss_at_step"] = None
    return small


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=train.PLAN)
    ap.add_argument("--gpu", required=True, help="label stored with the results, e.g. a40, a100, h200")
    ap.add_argument("--tokens", type=Path, required=True, help="the directory written by gpubench.train_text")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--does", default="main,grid", help="stages to run, in this order (default: main,grid)")
    ap.add_argument("--precision", choices=("mixed", "32-bit"), default=None, help="the main run's arithmetic, instead of the plan's")
    ap.add_argument("--smoke", action="store_true", help="a few steps of everything: tries the code, measures nothing")
    ap.add_argument("--device", default=None, help="default: cuda if there is one, else cpu")
    ap.add_argument("--stall-limit", type=float, default=0.0, metavar="SECONDS")
    ap.add_argument("--read-limit", type=float, default=0.0, metavar="SECONDS")
    args = ap.parse_args(argv)
    stages = [s for s in args.does.split(",") if s]
    if not stages or any(s not in ("main", "grid") for s in stages):
        ap.error("--does names main, grid or both")

    alive(args.stall_limit)
    import torch

    plan = train.load(args.plan)
    if args.smoke:
        plan = smoke_plan(plan)
    if args.precision:
        plan["train"]["precision"] = args.precision
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    job = Job(plan)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    earlier = json.loads((out / "env.json").read_text()) if (out / "env.json").exists() else {}
    env = {"gpu_label": args.gpu, "plan": plan, "smoke": args.smoke, "device": device, "stages": stages,
           "started_utc": earlier.get("started_utc", now), "invocations": earlier.get("invocations", 0) + 1,
           "compile_cache": {k: ("set" if k.endswith("_DIR") and os.environ.get(k) else os.environ.get(k))
                             for k in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_AUTOGRAD_CACHE")},
           **envinfo.collect()}
    env["calls"] = earlier.get("calls", []) + [{"started_utc": now, "gpu": env.get("gpu"), "host": env.get("host")}]
    (out / "env.json").write_text(json.dumps(env, indent=1, default=str))
    log(f"plan {plan['name']} on {args.gpu} ({device}): {', '.join(stages)}" + (" (smoke)" if args.smoke else ""))

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    monitor = GpuMonitor().start()
    status: dict[str, str] = {}
    try:
        text = load_text(plan, args.tokens, device, args.read_limit, args.stall_limit)
        for name in ("tokenizer.json", "tokens.json"):          # published with the records
            (out / name).write_bytes((args.tokens / name).read_bytes())
        for stage in stages:
            run = run_main if stage == "main" else run_grid
            status[stage] = run(plan, args.gpu, out, text, device, monitor, job, args.stall_limit)
    except Stop as stop:
        log(f"STOPPED: {stop.message}")
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        monitor.stop()
        monitor.dump(out / f"gpu_samples_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.csv.gz")
    env["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env["calls"][-1]["finished_utc"] = env["finished_utc"]
    (out / "env.json").write_text(json.dumps(env, indent=1, default=str))
    left = [s for s in stages if status.get(s) != "ok"]
    if left:
        log("not finished: " + ", ".join(f"{s} ({status.get(s, 'not run')})" for s in left))
        return 1
    (out / "COMPLETE").write_text(env["finished_utc"] + "\n")
    log("all stages finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
