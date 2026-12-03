"""Fixed-choice quality check: 450 four-option questions with answer keys, scored the same way for every model.

The model is asked for a single letter with greedy decoding. The reply is parsed with a strict rule
first (the reply starts with A-D) and a lenient rule second (the first standalone A-D anywhere);
replies that match neither count as wrong and are reported as invalid.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import aiohttp

from .client import RequestSpec, complete

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "quality" / "questions.jsonl"
SYSTEM = "You are a helpful assistant."
INSTRUCTION = (
    "Answer the following multiple-choice question. Reply with the letter of the correct option "
    "(A, B, C or D) and nothing else."
)
STRICT = re.compile(r"^\W*([ABCD])(?![A-Za-z])")
LENIENT = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")


def load_questions(limit: int | None = None) -> list[dict]:
    qs = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    if limit:
        # Keep the three tiers balanced when only part of the set is used (smoke runs).
        per = max(1, limit // 3)
        qs = [q for tier in ("easy", "medium", "hard") for q in [x for x in qs if x["tier"] == tier][:per]]
    return qs


def to_messages(q: dict) -> list[dict]:
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", q["choices"]))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{INSTRUCTION}\n\n{q['question']}\n\n{options}"}]


def parse_answer(text: str | None) -> tuple[str | None, str]:
    """Returns (letter or None, 'strict' | 'lenient' | 'invalid')."""
    if not text:
        return None, "invalid"
    m = STRICT.match(text.strip())
    if m:
        return m.group(1), "strict"
    m = LENIENT.search(text)
    if m:
        return m.group(1), "lenient"
    return None, "invalid"


async def run_quality(base_url: str, model: str, questions: list[dict], concurrency: int,
                      max_tokens: int, timeout_s: float = 600.0) -> tuple[list[dict], float]:
    records: list[dict | None] = [None] * len(questions)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(len(questions)):
        queue.put_nowait(i)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        t0 = time.perf_counter()

        async def worker() -> None:
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                q = questions[i]
                spec = RequestSpec(prompt_id=q["id"], messages=to_messages(q), max_tokens=max_tokens)
                t = time.perf_counter()
                text, usage, error = await complete(session, base_url, model, spec)
                letter, how = parse_answer(text)
                records[i] = {
                    "id": q["id"], "tier": q["tier"], "source": q["source"], "subject": q["subject"],
                    "answer": q["answer"], "predicted": letter, "parse": how,
                    "correct": letter == q["answer"], "reply": (text or "")[:80], "error": error,
                    "latency_s": round(time.perf_counter() - t, 4),
                    "prompt_tokens": (usage or {}).get("prompt_tokens"),
                    "completion_tokens": (usage or {}).get("completion_tokens"),
                }

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    return [r for r in records if r is not None], wall
