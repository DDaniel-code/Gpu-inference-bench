"""Model-free stand-in for an inference server, used to test the harness without a GPU.

It speaks the same subset of the OpenAI chat API as the real servers and has a known, configurable
speed, so the tests can check that the client measures what the server did:

  time to first token = ttft_base + ttft_per_char * (characters in the prompt)
  time between tokens = token_interval

With --max-concurrent N it serves at most N requests at a time and the others wait in line, first
come first served, like a server that is out of capacity. The wait comes before the first token.

/metrics serves counters and histograms in the Prometheus text format under the names vLLM uses
(see observability/metrics.yaml), so the monitoring code can be developed against the stub.

For fault drills (reliability/): POST /fault {"error_share": 0.5} makes that share of the requests
fail with HTTP 500, {"extra_delay_s": 2} delays every first token, {} ends both. With
--fail-start-file PATH the server refuses to start while that file exists, like a server that
is restarted while another process holds the GPU's memory.

    python -m gpubench.stub_server --port 8011
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]


class Histogram:
    def __init__(self) -> None:
        self.counts, self.sum, self.count = [0] * len(BUCKETS), 0.0, 0

    def observe(self, value: float) -> None:
        self.sum += value
        self.count += 1
        for i, bound in enumerate(BUCKETS):
            if value <= bound:
                self.counts[i] += 1

    def lines(self, name: str, labels: str) -> list[str]:
        out = [f"# TYPE {name} histogram"]
        out += [f'{name}_bucket{{le="{bound}",{labels}}} {n}' for bound, n in zip(BUCKETS, self.counts)]
        return out + [f'{name}_bucket{{le="+Inf",{labels}}} {self.count}', f"{name}_sum{{{labels}}} {self.sum}",
                      f"{name}_count{{{labels}}} {self.count}"]


def create_app(
    ttft_base: float = 0.05,
    ttft_per_char: float = 0.0,
    token_interval: float = 0.005,
    fail_over_chars: int | None = None,
    name: str = "stub",
    max_concurrent: int | None = None,
) -> FastAPI:
    app = FastAPI()
    app.state.active = 0
    app.state.max_active = 0
    app.state.waiting = 0
    app.state.max_waiting = 0
    slots = asyncio.Semaphore(max_concurrent) if max_concurrent else None
    counters = {"finished": 0, "prompt_tokens": 0, "generation_tokens": 0}
    fault = {"error_share": 0.0, "extra_delay_s": 0.0, "debt": 0.0}

    @app.post("/fault")
    async def set_fault(req: Request):
        body = await req.json()
        fault.update(error_share=float(body.get("error_share", 0.0)), extra_delay_s=float(body.get("extra_delay_s", 0.0)), debt=0.0)
        return {"error_share": fault["error_share"], "extra_delay_s": fault["extra_delay_s"]}

    def fails_now() -> bool:
        """Exactly the configured share of requests fails, evenly spread, so drills repeat."""
        fault["debt"] += fault["error_share"]
        if fault["debt"] >= 1.0 - 1e-9:
            fault["debt"] -= 1.0
            return True
        return False
    hist = {"ttft": Histogram(), "e2e": Histogram(), "queue": Histogram()}

    @app.get("/metrics")
    async def metrics():
        labels = f'model_name="{name}",engine="0"'
        full = app.state.active / max_concurrent if max_concurrent else 0.0
        lines = [
            "# TYPE vllm:num_requests_running gauge", f"vllm:num_requests_running{{{labels}}} {app.state.active}",
            "# TYPE vllm:num_requests_waiting gauge", f"vllm:num_requests_waiting{{{labels}}} {app.state.waiting}",
            "# TYPE vllm:kv_cache_usage_perc gauge", f"vllm:kv_cache_usage_perc{{{labels}}} {full}",
            "# TYPE vllm:request_success_total counter",
            f'vllm:request_success_total{{finished_reason="length",{labels}}} {counters["finished"]}',
            "# TYPE vllm:prompt_tokens_total counter", f"vllm:prompt_tokens_total{{{labels}}} {counters['prompt_tokens']}",
            "# TYPE vllm:generation_tokens_total counter",
            f"vllm:generation_tokens_total{{{labels}}} {counters['generation_tokens']}",
            *hist["ttft"].lines("vllm:time_to_first_token_seconds", labels),
            *hist["e2e"].lines("vllm:e2e_request_latency_seconds", labels),
            *hist["queue"].lines("vllm:request_queue_time_seconds", labels),
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.get("/stats")
    async def stats():
        return {"engine": "stub", "max_active": app.state.max_active, "active": app.state.active,
                "waiting": app.state.waiting, "max_waiting": app.state.max_waiting}

    @app.post("/stats/reset")
    async def reset():
        app.state.max_active = app.state.max_waiting = 0
        return {"ok": True}

    @app.post("/config")
    async def config(req: Request):
        return {"ok": True, **(await req.json())}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        prompt = "".join(m["content"] for m in body["messages"])
        n_out = int(body.get("max_tokens") or body.get("max_completion_tokens") or 16)
        prompt_tokens = max(1, len(prompt) // 4)
        if fail_over_chars is not None and len(prompt) > fail_over_chars:
            return JSONResponse({"error": {"message": "stub: simulated out of memory"}}, status_code=500)
        if fails_now():
            return JSONResponse({"error": {"message": "stub: injected fault"}}, status_code=500)
        first_delay = ttft_base + ttft_per_char * len(prompt) + fault["extra_delay_s"]

        if not body.get("stream"):
            # The quality test asks multiple-choice questions; the stub always answers "B".
            await asyncio.sleep(first_delay)
            answer = "B" if re.search(r"\bA\. ", prompt) else "stub"
            counters["finished"] += 1              # counted like a streamed request, as a real server does
            counters["generation_tokens"] += 1
            counters["prompt_tokens"] += prompt_tokens
            return {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            }

        async def gen():
            arrived = time.perf_counter()
            if slots is not None:
                app.state.waiting += 1
                app.state.max_waiting = max(app.state.max_waiting, app.state.waiting)
                try:
                    await slots.acquire()
                finally:
                    app.state.waiting -= 1
            app.state.active += 1
            app.state.max_active = max(app.state.max_active, app.state.active)
            try:
                t0 = time.perf_counter()
                hist["queue"].observe(t0 - arrived)
                yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                for i in range(n_out):
                    # Sleep until the scheduled time of token i, so timer jitter does not accumulate.
                    due = t0 + first_delay + i * token_interval
                    await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    if i == 0:
                        hist["ttft"].observe(time.perf_counter() - arrived)
                    counters["generation_tokens"] += 1
                    yield _sse({"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]})
                counters["finished"] += 1
                counters["prompt_tokens"] += prompt_tokens
                hist["e2e"].observe(time.perf_counter() - arrived)
                yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
                yield _sse({"choices": [], "usage": {"prompt_tokens": prompt_tokens,
                                                     "completion_tokens": n_out}})
                yield "data: [DONE]\n\n"
            finally:
                app.state.active -= 1
                if slots is not None:
                    slots.release()

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--name", default="stub", help="model name listed at /v1/models")
    ap.add_argument("--ttft-base", type=float, default=0.05)
    ap.add_argument("--ttft-per-char", type=float, default=0.0)
    ap.add_argument("--token-interval", type=float, default=0.005)
    ap.add_argument("--fail-over-chars", type=int, default=None)
    ap.add_argument("--max-concurrent", type=int, default=None, help="serve at most this many requests at a time")
    ap.add_argument("--fail-start-file", type=Path, default=None, help="refuse to start while this file exists")
    args = ap.parse_args()
    if args.fail_start_file is not None and args.fail_start_file.exists():
        print("stub: cannot start: the GPU's memory is held by another process (simulated with a marker file)", file=sys.stderr)
        sys.exit(1)
    app = create_app(args.ttft_base, args.ttft_per_char, args.token_interval, args.fail_over_chars, args.name,
                     args.max_concurrent)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
