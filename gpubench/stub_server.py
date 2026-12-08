"""Model-free stand-in for an inference server, used to test the harness without a GPU.

It speaks the same subset of the OpenAI chat API as the real servers and has a known, configurable
speed, so the tests can check that the client measures what the server did:

  time to first token = ttft_base + ttft_per_char * (characters in the prompt)
  time between tokens = token_interval

With --max-concurrent N it serves at most N requests at a time and the others wait in line, first
come first served, like a server that is out of capacity. The wait comes before the first token.

    python -m gpubench.stub_server --port 8011
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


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
        first_delay = ttft_base + ttft_per_char * len(prompt)

        if not body.get("stream"):
            # The quality test asks multiple-choice questions; the stub always answers "B".
            await asyncio.sleep(first_delay)
            answer = "B" if re.search(r"\bA\. ", prompt) else "stub"
            return {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            }

        async def gen():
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
                yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                for i in range(n_out):
                    # Sleep until the scheduled time of token i, so timer jitter does not accumulate.
                    due = t0 + first_delay + i * token_interval
                    await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    yield _sse({"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]})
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
    args = ap.parse_args()
    app = create_app(args.ttft_base, args.ttft_per_char, args.token_interval, args.fail_over_chars, args.name,
                     args.max_concurrent)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
