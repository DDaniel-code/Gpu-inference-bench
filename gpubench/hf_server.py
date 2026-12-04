"""Baseline server: plain Hugging Face Transformers `generate()` behind the same streaming chat API.

How it handles concurrent requests (this is the definition of the baseline):

  * One model, one GPU, one `generate()` call at a time.
  * Dynamic batching, no continuous batching. A batch starts as soon as `max_batch_size` requests are
    waiting, or `max_wait_ms` after the first one arrived, whichever comes first. The waiting requests
    are left-padded into one tensor and decoded together by a single `generate()` call.
  * Requests that arrive while a batch is running wait until it has finished.

The benchmark sets `max_batch_size` to the client's concurrency before every cell (POST /config), so
with N concurrent clients every `generate()` call holds N requests. That is the best case for static
batching: a real service with irregular arrivals would do worse.

Nothing else is tuned: default attention implementation, default key/value cache, no torch.compile,
no quantisation. Greedy decoding, repetition penalty off (the same settings the vLLM runs use).

    python -m gpubench.hf_server --model /path/to/snapshot --name qwen2.5-7b --port 8000
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer


@dataclass
class Job:
    messages: list[dict]
    max_new_tokens: int
    min_new_tokens: int
    events: asyncio.Queue = field(default_factory=asyncio.Queue)  # ("token", str) | ("done", usage) | ("error", str)


class BatchStreamer(BaseStreamer):
    """Receives one token per batch row at every decoding step and forwards it to that row's request."""

    def __init__(self, jobs: list[Job], tokenizer, loop: asyncio.AbstractEventLoop, eos_ids: set[int]):
        self.jobs, self.tok, self.loop, self.eos = jobs, tokenizer, loop, eos_ids
        self.prompt_seen = False
        self.counts = [0] * len(jobs)
        self.finished = [False] * len(jobs)

    def put(self, value) -> None:
        if not self.prompt_seen:          # the first call hands over the prompt itself
            self.prompt_seen = True
            return
        ids = value.reshape(-1).tolist()
        for row, tid in enumerate(ids):
            if self.finished[row]:
                continue
            job = self.jobs[row]
            if tid in self.eos and self.counts[row] >= job.min_new_tokens:
                self.finished[row] = True
                continue
            self.counts[row] += 1
            piece = self.tok.decode([tid], skip_special_tokens=True) or " "
            self.loop.call_soon_threadsafe(job.events.put_nowait, ("token", piece))
            if self.counts[row] >= job.max_new_tokens:
                self.finished[row] = True

    def end(self) -> None:
        pass


class Engine:
    def __init__(self, model, tokenizer, max_batch_size: int = 1, max_wait_ms: float = 100.0,
                 load_seconds: float = 0.0):
        self.model, self.tok, self.load_seconds = model, tokenizer, load_seconds
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        self.max_batch_size, self.max_wait_ms = max_batch_size, max_wait_ms
        self.queue: asyncio.Queue[Job] = asyncio.Queue()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.batches = 0
        self.batch_sizes: list[int] = []

    @classmethod
    def load(cls, model_path: str, dtype: str, device: str, max_batch_size: int, max_wait_ms: float) -> "Engine":
        tok = AutoTokenizer.from_pretrained(model_path)
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype), device_map={"": device})
        return cls(model, tok, max_batch_size, max_wait_ms, load_seconds=time.time() - t0)

    async def batch_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            jobs = [await self.queue.get()]
            deadline = loop.time() + self.max_wait_ms / 1000.0
            while len(jobs) < self.max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    jobs.append(await asyncio.wait_for(self.queue.get(), remaining))
                except asyncio.TimeoutError:
                    break
            await loop.run_in_executor(self.pool, self.run_batch, jobs, loop)

    def run_batch(self, jobs: list[Job], loop: asyncio.AbstractEventLoop) -> None:
        def emit(job: Job, event: tuple) -> None:
            loop.call_soon_threadsafe(job.events.put_nowait, event)

        self.batches += 1
        self.batch_sizes.append(len(jobs))
        streamer = None
        try:
            texts = [
                self.tok.apply_chat_template(j.messages, tokenize=False, add_generation_prompt=True)
                for j in jobs
            ]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            prompt_tokens = enc["attention_mask"].sum(dim=1).tolist()
            streamer = BatchStreamer(jobs, self.tok, loop, self.eos_ids)
            with torch.inference_mode():
                self.model.generate(
                    **enc,
                    max_new_tokens=max(j.max_new_tokens for j in jobs),
                    min_new_tokens=max(j.min_new_tokens for j in jobs),
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    repetition_penalty=1.0,
                    streamer=streamer,
                    pad_token_id=self.tok.pad_token_id,
                )
            for row, job in enumerate(jobs):
                usage = {"prompt_tokens": int(prompt_tokens[row]), "completion_tokens": streamer.counts[row]}
                emit(job, ("done", usage))
        except Exception as exc:  # noqa: BLE001 - an out-of-memory batch must not kill the server
            kind = "out of memory" if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower() else type(exc).__name__
            for job in jobs:
                emit(job, ("error", f"{kind}: {str(exc)[:200]}"))
        finally:
            del streamer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def create_app(engine: Engine, name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(engine.batch_loop())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.get("/stats")
    async def stats():
        cuda = torch.cuda.is_available()
        return {
            "engine": "hf",
            "load_seconds": round(engine.load_seconds, 1),
            "max_batch_size": engine.max_batch_size,
            "max_wait_ms": engine.max_wait_ms,
            "batches": engine.batches,
            "batch_sizes": engine.batch_sizes[-200:],
            "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20) if cuda else None,
        }

    @app.post("/stats/reset")
    async def reset():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        engine.batches = 0
        engine.batch_sizes.clear()
        return {"ok": True}

    @app.post("/config")
    async def config(req: Request):
        body = await req.json()
        if "max_batch_size" in body:
            engine.max_batch_size = int(body["max_batch_size"])
        if "max_wait_ms" in body:
            engine.max_wait_ms = float(body["max_wait_ms"])
        return {"ok": True, "max_batch_size": engine.max_batch_size, "max_wait_ms": engine.max_wait_ms}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 128)
        job = Job(body["messages"], max_new, int(body.get("min_tokens") or 0))
        await engine.queue.put(job)

        if not body.get("stream"):
            pieces = []
            while True:
                kind, value = await job.events.get()
                if kind == "token":
                    pieces.append(value)
                elif kind == "error":
                    return JSONResponse({"error": {"message": value}}, status_code=500)
                else:
                    return {"model": name, "usage": value, "choices": [{
                        "index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "".join(pieces)}}]}

        async def gen():
            yield _sse({"model": name, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
            while True:
                kind, value = await job.events.get()
                if kind == "token":
                    yield _sse({"model": name, "choices": [{"index": 0, "delta": {"content": value}}]})
                elif kind == "error":
                    yield _sse({"error": {"message": value}})
                    break
                else:
                    reason = "length" if value["completion_tokens"] >= max_new else "stop"
                    yield _sse({"model": name, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
                    yield _sse({"model": name, "choices": [], "usage": value})
                    break
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local snapshot directory or Hub id")
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-batch-size", type=int, default=1)
    ap.add_argument("--max-wait-ms", type=float, default=100.0)
    args = ap.parse_args()
    engine = Engine.load(args.model, args.dtype, args.device, args.max_batch_size, args.max_wait_ms)
    uvicorn.run(create_app(engine, args.name), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
