"""Load generator for OpenAI-compatible streaming chat endpoints.

Closed loop (run_load, used for every published number): `concurrency` workers share one list of
requests. Each worker sends a request, reads the server-sent event stream to the end, then
immediately sends the next one, so exactly `concurrency` requests are in flight until the list runs
out. The same code drives vLLM, the Transformers baseline and the stub server used in the tests.

Open loop (run_open_loop): every request has a due time fixed before the run (gpubench/arrivals.py)
and is sent then, whether or not earlier requests have returned. Its latency is also reported from
the due time (`*_from_due_s`), so time spent waiting anywhere, in the server's queue or in this
client, is part of the number instead of being hidden by a later send.

Timing definitions (all from the client's side, `time.perf_counter`):
  ttft_s   request sent -> first stream chunk that carries generated text
  e2e_s    request sent -> end of stream
  decode   (completion_tokens - 1) / (last text chunk - first text chunk): tokens/s after the first token
Token counts come from the server's `usage` block (requested with stream_options.include_usage), not
from counting chunks, because a server may put several tokens into one chunk.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field

import aiohttp


@dataclass
class RequestSpec:
    prompt_id: str
    messages: list[dict]
    max_tokens: int
    min_tokens: int | None = None          # set equal to max_tokens for fixed-length output
    extra: dict = field(default_factory=dict)


@dataclass
class RequestResult:
    prompt_id: str
    ok: bool
    t_start: float = 0.0                   # seconds since the start of the repeat
    ttft_s: float | None = None
    e2e_s: float | None = None
    t_last_token_s: float | None = None    # request sent -> last text chunk
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    n_chunks: int = 0
    finish_reason: str | None = None
    error: str | None = None
    text: str = ""
    t_due: float | None = None             # open loop only: when the request was due, same clock as t_start
    timed_out: bool = False                # the request was sent and got no complete answer within the time limit
    dropped: bool = False                  # open loop only: never sent, because the client's backlog was full

    @property
    def outcome(self) -> str:
        return "ok" if self.ok else "dropped" if self.dropped else "timeout" if self.timed_out else "error"

    @property
    def send_delay_s(self) -> float | None:
        """Open loop: how much later than due the request left this client."""
        return None if self.t_due is None else self.t_start - self.t_due

    @property
    def ttft_from_due_s(self) -> float | None:
        return None if self.t_due is None or self.ttft_s is None else self.send_delay_s + self.ttft_s

    @property
    def e2e_from_due_s(self) -> float | None:
        return None if self.t_due is None or self.e2e_s is None else self.send_delay_s + self.e2e_s

    def to_record(self, keep_text: bool = False) -> dict:
        d = asdict(self)
        text = d.pop("text")
        d["completion_chars"] = len(text)
        if keep_text:
            d["text"] = text
        d.pop("timed_out"), d.pop("dropped")
        if d.pop("t_due") is not None:     # closed-loop records keep the fields they always had
            d.update(t_due=self.t_due, send_delay_s=self.send_delay_s,
                     ttft_from_due_s=self.ttft_from_due_s, e2e_from_due_s=self.e2e_from_due_s, outcome=self.outcome)
        for k in ("t_start", "ttft_s", "e2e_s", "t_last_token_s", "t_due", "send_delay_s", "ttft_from_due_s", "e2e_from_due_s"):
            if d.get(k) is not None:
                d[k] = round(d[k], 5)
        return d


def build_payload(model: str, spec: RequestSpec, stream: bool = True) -> dict:
    payload = {
        "model": model,
        "messages": spec.messages,
        "max_tokens": spec.max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if spec.min_tokens:
        payload["min_tokens"] = spec.min_tokens
    payload.update(spec.extra)
    return payload


async def send_one(
    session: aiohttp.ClientSession, base_url: str, model: str, spec: RequestSpec, t_origin: float
) -> RequestResult:
    res = RequestResult(prompt_id=spec.prompt_id, ok=False)
    t0 = time.perf_counter()
    res.t_start = t0 - t_origin
    t_first = t_last = None
    pieces: list[str] = []
    try:
        async with session.post(f"{base_url}/v1/chat/completions", json=build_payload(model, spec)) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                res.e2e_s = time.perf_counter() - t0
                return res
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    err = obj["error"]
                    res.error = str(err.get("message", err) if isinstance(err, dict) else err)[:300]
                    continue
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if text:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        res.n_chunks += 1
                        pieces.append(text)
                    if choice.get("finish_reason"):
                        res.finish_reason = choice["finish_reason"]
                usage = obj.get("usage")
                if usage:
                    res.prompt_tokens = usage.get("prompt_tokens")
                    res.completion_tokens = usage.get("completion_tokens")
    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
        res.error = f"{type(exc).__name__}: {exc}"[:300]
        res.timed_out = isinstance(exc, asyncio.TimeoutError)
    t_end = time.perf_counter()
    res.e2e_s = t_end - t0
    res.text = "".join(pieces)
    if t_first is not None:
        res.ttft_s = t_first - t0
        res.t_last_token_s = t_last - t0
    if res.error is None and t_first is None:
        res.error = "stream ended without any generated text"
    if res.error is None and res.completion_tokens is None:
        res.error = "server sent no usage block"
    res.ok = res.error is None
    return res


async def run_load(
    base_url: str,
    model: str,
    specs: list[RequestSpec],
    concurrency: int,
    request_timeout_s: float = 1800.0,
) -> tuple[list[RequestResult], float]:
    """Send all `specs` with `concurrency` requests in flight. Returns (results in spec order, wall seconds)."""
    results: list[RequestResult | None] = [None] * len(specs)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(len(specs)):
        queue.put_nowait(i)
    timeout = aiohttp.ClientTimeout(total=request_timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        t_origin = time.perf_counter()

        async def worker() -> None:
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results[i] = await send_one(session, base_url, model, specs[i], t_origin)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t_origin
    return [r for r in results if r is not None], wall


async def run_open_loop(
    base_url: str,
    model: str,
    specs: list[RequestSpec],
    arrivals: list[float],
    request_timeout_s: float = 120.0,
    max_in_flight: int | None = 256,
    max_backlog: int | None = 1024,
    stats: dict | None = None,
) -> tuple[list[RequestResult], float]:
    """Send specs[i] at arrivals[i] seconds after the start, whether or not earlier requests have
    returned. Returns (results in arrival order, wall seconds until the last answer).

    An open loop has no natural limit: against a server that has stopped answering, the number of
    open requests would grow for as long as the schedule lasts. So the client has two limits, and
    what they did is recorded, never hidden:

    `max_in_flight`  at most this many requests are open. A request that is due while all are in
                     use waits here, in the client's backlog. That wait is in send_delay_s and so
                     in the *_from_due_s latencies.
    `max_backlog`    at most this many requests wait in the backlog. A request that is due while it
                     is full is dropped: never sent, recorded as failed with dropped=True.
    `request_timeout_s` counts from the actual send; a request that runs into it has timed_out=True.

    None switches a limit off. `stats`, if given, receives backlog_peak (the most requests that
    waited in the client at once) and dropped.
    """
    if len(specs) != len(arrivals):
        raise ValueError(f"{len(specs)} requests for {len(arrivals)} arrival times")
    slots = asyncio.Semaphore(max_in_flight) if max_in_flight else None
    timeout = aiohttp.ClientTimeout(total=request_timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    waiting = backlog_peak = dropped = 0
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        t_origin = time.perf_counter()

        async def one(i: int) -> RequestResult:
            nonlocal waiting, backlog_peak, dropped
            wait = t_origin + arrivals[i] - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            if slots is not None and slots.locked():
                if max_backlog is not None and waiting >= max_backlog:
                    dropped += 1
                    return RequestResult(prompt_id=specs[i].prompt_id, ok=False, t_start=time.perf_counter() - t_origin,
                                         error="dropped: the client's backlog was full", dropped=True, t_due=arrivals[i])
                waiting += 1
                backlog_peak = max(backlog_peak, waiting)
                try:
                    await slots.acquire()
                finally:
                    waiting -= 1
            elif slots is not None:
                await slots.acquire()
            try:
                res = await send_one(session, base_url, model, specs[i], t_origin)
            finally:
                if slots is not None:
                    slots.release()
            res.t_due = arrivals[i]
            return res

        results = await asyncio.gather(*(one(i) for i in range(len(specs))))
        wall = time.perf_counter() - t_origin
    if stats is not None:
        stats.update(backlog_peak=backlog_peak, dropped=dropped)
    return list(results), wall


async def complete(
    session: aiohttp.ClientSession, base_url: str, model: str, spec: RequestSpec
) -> tuple[str | None, dict | None, str | None]:
    """One non-streaming request (used by the quality evaluation). Returns (text, usage, error)."""
    try:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=build_payload(model, spec, stream=False)
        ) as resp:
            if resp.status != 200:
                return None, None, f"HTTP {resp.status}: {(await resp.text())[:300]}"
            obj = await resp.json()
            msg = obj["choices"][0]["message"]
            return msg.get("content") or "", obj.get("usage"), None
    except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, json.JSONDecodeError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"[:300]
