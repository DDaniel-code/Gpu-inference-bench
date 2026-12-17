"""Run a benchmark plan on the machine this script is started on.

    python -m gpubench.runner --plan configs/plan_full.yaml --gpu l4 --out results/raw/l4

For every stage of the plan (one model on one engine) the runner downloads the pinned model, starts
the server, and for every (prompt length, concurrency) cell does one untimed warm-up round followed
by `repeats` timed repeats. It writes, under <out>/<model>__<engine>/:

  requests.jsonl  one line per timed request (latencies, token counts, status)
  repeats.jsonl   one line per timed repeat (wall time, aggregate tokens/s, GPU statistics)
  cells.jsonl     one line per cell (status: ok / failed / skipped_slow, warm-up time, first error)
  samples.jsonl   the generated text of the first request of each cell, for eyeballing
  quality.jsonl   one line per quality question (stages with quality: true)
  stage.json      model revision, server command, start-up time, exit status
  server.log.gz   the server's own log

and <out>/env.json (hardware, driver, package versions, plan, prompt checksums) and
<out>/gpu_samples_<time>.csv.gz (every nvidia-smi sample of the run).

A stage that finished is never run again, so the same command can be repeated until the plan is
complete; that is how a plan is run on a batch queue whose time limit is shorter than the plan.
--stop-before gives the time at which the job will be killed: no stage is started in the last
--min-left-min minutes before it, and a stage that is cut off is run again from its start by the next
call. --one-stage runs only the next unfinished stage. When every stage has finished, <out>/COMPLETE
is written.

Optional keys of a plan, all off by default:
  start_timeout_s   seconds the server may take to answer (1500)
  stuck_after_s     no warm-up round, timed repeat or quality pass takes this long unless the server hangs: end
                    the whole run with exit code 3 when one does, or when the server is not ready in time
  quality.passes    ask the questions this many times; later passes go to quality_pass<n>.jsonl
  stages[].overrides  plan values that differ for one stage
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path

import yaml

from . import envinfo, prompts, quality
from .client import RequestSpec, run_load
from .gpumon import GpuMonitor
from .servers import Server, Stuck

ROOT = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def download_model(spec: dict) -> tuple[str, float]:
    from huggingface_hub import snapshot_download  # only needed on the benchmark machine

    t0 = time.time()
    path = snapshot_download(
        spec["repo"], revision=spec["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    return path, time.time() - t0


def limited(coro, plan: dict, what: str):
    """Run `coro`; if the plan has a limit and it passes, the server is taken to hang."""
    limit = plan.get("stuck_after_s")
    if not limit:
        return asyncio.run(coro)

    async def inner():
        return await asyncio.wait_for(coro, limit)

    try:
        return asyncio.run(inner())
    except asyncio.TimeoutError:
        raise Stuck(f"{what} did not finish in {limit} s") from None


def cell_specs(label: str, n: int, out_tokens: int, warmup: bool = False) -> list[RequestSpec]:
    first = prompts.MEASURE_POOL if warmup else 0
    return [RequestSpec(prompts.prompt_id(label, first + i), prompts.messages(label, first + i),
                        max_tokens=out_tokens, min_tokens=out_tokens) for i in range(n)]


def stage_done(stage: dict, out: Path) -> bool:
    done = out / f"{stage['model']}__{stage['engine']}" / "DONE"
    return done.exists() and done.read_text().strip() == "ok"


def run_stage(stage: dict, plan: dict, models: dict, gpu: str, out: Path, monitor: GpuMonitor) -> None:
    name, engine = stage["model"], stage["engine"]
    plan = {**plan, **stage.get("overrides", {})}
    stuck: Stuck | None = None
    sdir = out / f"{name}__{engine}"
    if stage_done(stage, out):
        log(f"stage {name}/{engine}: already done, skipping")   # lets a relaunched instance resume
        return
    if sdir.exists():
        shutil.rmtree(sdir)      # a half-finished earlier attempt
    sdir.mkdir(parents=True)
    meta: dict = {"gpu": gpu, "model": name, "engine": engine, "started_unix": time.time()}
    model_path = None
    if engine != "stub":
        meta.update({k: models[name][k] for k in ("repo", "revision", "license")})
        log(f"stage {name}/{engine}: downloading {models[name]['repo']}@{models[name]['revision'][:8]}")
        model_path, meta["download_s"] = download_model(models[name])
        log(f"download took {meta['download_s']:.0f}s")
    # The server writes its log while it is being measured. On a cluster the results directory is on a
    # network file system, where a write can block for seconds: keep the live log on local storage.
    live_dir = Path(tempfile.mkdtemp(prefix="gpubench-", dir=os.environ.get("GPUBENCH_LIVE_LOG_DIR") or None))
    live_log = live_dir / "server.log"
    server = Server(engine, name, model_path, plan, live_log)
    meta["server_command"] = [c if c != str(model_path) else "<model snapshot>" for c in server.command()]
    base = {"gpu": gpu, "model": name, "engine": engine}
    out_tokens = plan["output_tokens"]
    try:
        server.start(plan.get("start_timeout_s", 1500.0))
        meta["startup_s"] = round(server.startup_s, 1)
        log(f"server ready after {server.startup_s:.0f}s")
        for label in stage.get("prompt_lengths", plan["prompt_lengths"]):
            for conc in stage["concurrency"]:
                if any(s["prompt"] == label and s["concurrency"] == conc for s in plan.get("skip", [])):
                    continue
                run_cell(server, plan, {**base, "prompt": label, "concurrency": conc}, out_tokens, sdir, monitor)
                if not server.alive():
                    raise RuntimeError(f"server died during {label}/c{conc}: {server.log_tail()}")
        cells = [json.loads(line) for line in (sdir / "cells.jsonl").read_text().splitlines()] \
            if (sdir / "cells.jsonl").exists() else []
        if not any(c["status"] in ("ok", "partial") for c in cells):
            raise RuntimeError(f"no cell could be measured; first error: {next((c.get('error') for c in cells), None)}")
        if stage.get("quality"):
            run_quality_stage(server, plan, base, sdir, monitor)
        meta["server_stats"] = server.stats()
        meta["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - one broken stage must not stop the others
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        if isinstance(exc, Stuck) and plan.get("stuck_after_s"):
            stuck = exc
        log(f"stage {name}/{engine} FAILED: {meta['error'][:500]}")
        traceback.print_exc()
    finally:
        server.stop()
        meta.setdefault("status", "interrupted")     # the job was ended from outside; the stage is run again
        meta["finished_unix"] = time.time()
        (sdir / "stage.json").write_text(json.dumps(meta, indent=1))
        if live_log.exists():
            with open(live_log, "rb") as src, gzip.open(sdir / "server.log.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
        shutil.rmtree(live_dir, ignore_errors=True)
        (sdir / "DONE").write_text(meta["status"] + "\n")
    if stuck:
        raise stuck


def run_cell(server: Server, plan: dict, cell: dict, out_tokens: int, sdir: Path, monitor: GpuMonitor) -> None:
    label, conc = cell["prompt"], cell["concurrency"]
    n = plan["requests_per_repeat"][conc]
    timeout = plan["request_timeout_s"]
    server.configure(max_batch_size=conc)
    tag = f"{cell['model']}/{cell['engine']} {label} c={conc}"

    t0 = time.time()
    warm, warm_wall = limited(run_load(server.base_url, cell["model"], cell_specs(label, conc, out_tokens, True),
                                       conc, timeout), plan, f"{tag}: the warm-up round")
    errors = [r.error for r in warm if not r.ok]
    status = {"warmup_s": round(warm_wall, 2), "started_unix": t0}
    if errors:
        log(f"{tag}: warm-up failed ({len(errors)}/{len(warm)}): {errors[0][:120]}")
        append_jsonl(sdir / "cells.jsonl", [{**cell, **status, "status": "failed", "error": errors[0]}])
        return
    if warm_wall > plan["max_warmup_s"]:
        log(f"{tag}: warm-up took {warm_wall:.0f}s, skipping cell")
        append_jsonl(sdir / "cells.jsonl", [{**cell, **status, "status": "skipped_slow", "error": None}])
        return

    first_error = None
    for rep in range(plan["repeats"]):
        server.stats(reset=True)
        t_start = time.time()
        results, wall = limited(run_load(server.base_url, cell["model"], cell_specs(label, n, out_tokens),
                                         conc, timeout), plan, f"{tag}: repeat {rep}")
        t_end = time.time()
        ok = [r for r in results if r.ok]
        first_error = first_error or next((r.error for r in results if not r.ok), None)
        out_tok = sum(r.completion_tokens or 0 for r in ok)
        in_tok = sum(r.prompt_tokens or 0 for r in ok)
        row = {**cell, "repeat": rep, "n_requests": len(results), "n_ok": len(ok),
               "wall_s": round(wall, 4), "output_tokens": out_tok, "prompt_tokens": in_tok,
               "agg_output_tok_s": round(out_tok / wall, 3) if wall > 0 else None,
               "t_start_unix": round(t_start, 3), "t_end_unix": round(t_end, 3),
               **monitor.window(t_start, t_end)}
        stats = server.stats()
        if stats:
            row.update({k: stats.get(k) for k in ("torch_peak_allocated_mib", "torch_peak_reserved_mib", "batches")})
            row["batch_sizes"] = stats.get("batch_sizes")
        append_jsonl(sdir / "repeats.jsonl", [row])
        append_jsonl(sdir / "requests.jsonl", [{**cell, "repeat": rep, **r.to_record()} for r in results])
        if rep == 0 and results:
            append_jsonl(sdir / "samples.jsonl", [{**cell, **results[0].to_record(keep_text=True)}])
        log(f"{tag} rep {rep}: {len(ok)}/{len(results)} ok, {wall:.1f}s, {row['agg_output_tok_s']} tok/s, "
            f"util {row.get('gpu_util_mean')}%, vram {row.get('vram_peak_mib')} MiB")
    append_jsonl(sdir / "cells.jsonl", [{**cell, **status, "status": "ok" if first_error is None else "partial",
                                         "error": first_error}])


def run_quality_stage(server: Server, plan: dict, base: dict, sdir: Path, monitor: GpuMonitor) -> None:
    cfg = plan["quality"]
    questions = quality.load_questions(cfg.get("limit"))
    server.configure(max_batch_size=cfg["concurrency"])
    for n in range(1, cfg.get("passes", 1) + 1):
        suffix = "" if n == 1 else f"_pass{n}"          # the summary tables read the first pass only
        t0 = time.time()
        records, wall = limited(quality.run_quality(server.base_url, base["model"], questions,
                                                    cfg["concurrency"], cfg["max_tokens"]), plan, f"quality pass {n}")
        append_jsonl(sdir / f"quality{suffix}.jsonl", [{**base, **r} for r in records])
        correct = sum(r["correct"] for r in records)
        (sdir / f"quality_run{suffix}.json").write_text(json.dumps(
            {**base, "n": len(records), "correct": correct, "wall_s": round(wall, 2),
             "concurrency": cfg["concurrency"], **monitor.window(t0, time.time())}, indent=1))
        log(f"quality {base['model']}{suffix}: {correct}/{len(records)} correct in {wall:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--gpu", required=True, help="label stored with the results, e.g. l4, a10g, l40s")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=str(ROOT / "configs" / "models.yaml"))
    ap.add_argument("--one-stage", action="store_true",
                    help="run only the next unfinished stage, then exit; repeat the command to continue")
    ap.add_argument("--stop-before", type=float, default=None, metavar="UNIX_TIME",
                    help="when this job will be killed, e.g. $SLURM_JOB_END_TIME")
    ap.add_argument("--min-left-min", type=float, default=10.0,
                    help="with --stop-before: do not start a stage with less than this many minutes left")
    args = ap.parse_args()

    plan = yaml.safe_load(Path(args.plan).read_text())
    models = yaml.safe_load(Path(args.models).read_text())["models"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    earlier = json.loads((out / "env.json").read_text()) if (out / "env.json").exists() else {}
    env = {"gpu_label": args.gpu, "plan": plan, "prompt_manifest": prompts.manifest(),
           "started_utc": earlier.get("started_utc", now),      # of the first call, when this one continues a run
           "invocations": earlier.get("invocations", 0) + 1, **envinfo.collect()}
    # one entry per call: on a batch queue the calls of one run can land on different nodes
    env["calls"] = earlier.get("calls", []) + [{"started_utc": now, "gpu": env.get("gpu"), "host": env.get("host")}]
    (out / "env.json").write_text(json.dumps(env, indent=1))
    todo = [s for s in plan["stages"] if not stage_done(s, out)]
    log(f"plan {plan['name']} on {args.gpu}: {len(plan['stages'])} stages, {len(todo)} to run; GPU {env.get('gpu')}")

    # a batch system ends a job with SIGTERM: leave through the finally blocks, so that the server is
    # stopped and the GPU samples collected so far are written
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    monitor = GpuMonitor().start()
    code = 0
    try:
        for stage in plan["stages"]:
            unfinished = stage in todo
            if unfinished and args.stop_before and args.stop_before - time.time() < args.min_left_min * 60:
                log(f"{(args.stop_before - time.time()) / 60:.0f} min left, not starting another stage")
                break
            run_stage(stage, plan, models, args.gpu, out, monitor)
            if unfinished and args.one_stage:
                break
    except Stuck as exc:
        log(f"STOPPED: {exc}")
        code = 3
    finally:
        monitor.stop()
        monitor.dump(out / f"gpu_samples_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.csv.gz")
    env["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env["calls"][-1]["finished_utc"] = env["finished_utc"]
    (out / "env.json").write_text(json.dumps(env, indent=1))
    left = [s for s in plan["stages"] if not stage_done(s, out)]
    if left:
        log(f"{len(left)} stage(s) not finished: " + ", ".join(f"{s['model']}/{s['engine']}" for s in left))
    else:
        (out / "COMPLETE").write_text(env["finished_utc"] + "\n")
        log("all stages finished")
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
