"""Open-loop load at rising rates against one server, until the promise has clearly broken.

    python -m capacity.sweep --out results/capacity/stub --rates 5,10,15,20,25,30 --seconds 20       # stub server, no GPU
    python -m capacity.sweep --out DIR --engine vllm --model qwen2.5-7b --plan configs/plan_full.yaml \\
        --rates 4,8,12,16,20,24 --seconds 120 --output-tokens 128

One server is started and stays up. Each rate is a run of gpubench/openloop.py with Poisson
arrivals (its own seed) in DIR/rate-<n>/, judged by capacity/plan.py against the promise. A run ends
when every request has an answer or has timed out, so the next rate starts on an idle server.
Before the first rate there is one short run that is not kept. The sweep stops after --stop-after rates in a row that broke the promise: above the limit a run only
costs time. DIR/sweep.json has the settings and DIR/report.{json,md} the judgement.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import yaml

from gpubench import openloop
from gpubench.servers import Server

from . import plan as planning

# the stub as a server with a hard limit: 4 requests at a time, each 0.04 s + 16 tokens x 0.01 s = 0.2 s, so 20 requests a second
STUB_ARGS = ["--ttft-base", "0.04", "--token-interval", "0.01", "--max-concurrent", "4"]


def run(out: Path, rates: list[float], seconds: float, promise: dict, *, engine: str = "stub", model_name: str = "stub-model",
        model_path: str | None = None, plan: dict | None = None, prompt: str = "short", output_tokens: int = 16,
        request_timeout_s: float = 60.0, start_timeout_s: float = 60.0, pause_s: float = 2.0, stop_after: int = 2,
        max_in_flight: int = 256) -> dict:
    if sorted(rates) != list(rates) or len(set(rates)) != len(rates) or not rates or rates[0] <= 0:
        raise ValueError("rates must be positive and rising")
    out.mkdir(parents=True, exist_ok=True)
    # The server writes its log while it is being measured. On a cluster `out` is on a network file
    # system, where a write can block for seconds: the live log is on local storage and copied at the end.
    live = Path(tempfile.mkdtemp(prefix="gpubench-", dir=os.environ.get("GPUBENCH_LIVE_LOG_DIR") or None))
    server = Server(engine, model_name, model_path, {"stub_args": STUB_ARGS, **(plan or {})}, live / "server.log")
    settings = {"engine": engine, "model": model_name, "prompt": prompt, "output_tokens": output_tokens, "seconds": seconds,
                "rates_asked": list(rates), "request_timeout_s": request_timeout_s, "max_in_flight": max_in_flight,
                "stop_after": stop_after, "promise": promise}
    done: list[Path] = []
    try:
        server.start(timeout_s=start_timeout_s)
        settings["startup_s"] = round(server.startup_s, 2)
        # one short run that is not kept: the first requests of a fresh server are slower than the rest
        openloop.run(server.base_url, model_name, {"pattern": "steady", "rate": min(rates[0], 2.0), "duration_s": min(seconds, 10.0)},
                     prompt=prompt, output_tokens=output_tokens, request_timeout_s=request_timeout_s)
        in_a_row = 0
        for i, rate in enumerate(rates, 1):
            path = out / f"rate-{rate:g}"
            openloop.run(server.base_url, model_name, {"pattern": "poisson", "rate": rate, "duration_s": seconds, "seed": i},
                         prompt=prompt, output_tokens=output_tokens, request_timeout_s=request_timeout_s,
                         max_in_flight=max_in_flight, slo_ttft_s=promise["first_token_s"], out=path)
            done.append(path)
            verdict = planning.read_run(path, promise)
            print(f"rate {verdict['rate']:.2f}: {'kept' if verdict['kept'] else 'broken: ' + ', '.join(verdict['why'])}", flush=True)
            in_a_row = 0 if verdict["kept"] else in_a_row + 1
            if not server.alive():
                settings["ended"] = f"the server died during rate {rate:g}"
                break
            if in_a_row >= stop_after:
                settings["ended"] = f"{stop_after} rates in a row broke the promise"
                break
            time.sleep(pause_s)
        else:
            settings["ended"] = "all rates run"
    finally:
        server.stop()
        if engine != "stub" and (live / "server.log").exists():
            shutil.copy(live / "server.log", out / "server.log")
        shutil.rmtree(live, ignore_errors=True)
    settings["rates_run"] = [p.name for p in done]
    (out / "sweep.json").write_text(json.dumps(settings, indent=2) + "\n")
    rep = planning.report(done, promise)
    (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "report.md").write_text(planning.markdown(rep))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rates", required=True, help="requests a second, rising, e.g. 4,8,12,16")
    ap.add_argument("--seconds", type=float, default=20.0, help="seconds of arrivals at each rate")
    ap.add_argument("--engine", default="stub", choices=["stub", "vllm"])
    ap.add_argument("--model", default="stub-model", help="for vllm: a name in configs/models.yaml (the model must be on disk already)")
    ap.add_argument("--model-path", default=None, help="for vllm: where the model is on disk")
    ap.add_argument("--plan", type=Path, default=None, help="a plan file whose vllm_args and max_model_len are used")
    ap.add_argument("--promise", type=Path, default=None, help="default: capacity/promise.yaml")
    ap.add_argument("--prompt", default="short")
    ap.add_argument("--output-tokens", type=int, default=16)
    ap.add_argument("--request-timeout", type=float, default=60.0)
    ap.add_argument("--start-timeout", type=float, default=60.0)
    ap.add_argument("--max-in-flight", type=int, default=256,
                    help="most requests the load generator keeps open; set it above what the server works on at once, so that a queue forms in the server")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between two rates")
    ap.add_argument("--stop-after", type=int, default=2, help="stop after this many rates in a row that broke the promise")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.plan.read_text()) if a.plan else {}
    plan = {k: cfg[k] for k in ("vllm_args", "max_model_len") if k in cfg}
    if a.engine == "vllm" and not (a.model_path and "max_model_len" in plan):
        ap.error("--engine vllm needs --model-path and a --plan with max_model_len")
    rep = run(a.out, [float(x) for x in a.rates.split(",")], a.seconds, planning.load_promise(a.promise), engine=a.engine,
              model_name=a.model, model_path=a.model_path, plan=plan, prompt=a.prompt, output_tokens=a.output_tokens,
              request_timeout_s=a.request_timeout, start_timeout_s=a.start_timeout, pause_s=a.pause, stop_after=a.stop_after,
              max_in_flight=a.max_in_flight)
    print(planning.markdown(rep), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
