"""Deterministic benchmark prompts.

Every prompt is a slice of one public-domain text file followed by the same instruction, so every
model, engine and GPU receives byte-identical requests. Prompt `i` of a given length label always
starts at the same offset in the corpus; nothing is random at run time.

The three length labels are calibrated (scripts/calibrate_prompts.py) so that the whole chat prompt,
including the chat template, is about 256 / 2,048 / 6,144 tokens for the Qwen2.5 tokenizer. Other
tokenizers split the same text slightly differently; the token count each server actually saw is
recorded with every request.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus" / "tinyshakespeare.txt"
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"

SYSTEM_PROMPT = "You are a helpful assistant."
INSTRUCTION = (
    "Summarize in detail what happens in the excerpt above, then describe each speaker's motives "
    "and the mood of the scene."
)

# label -> number of corpus characters in the passage (calibrated, see module docstring)
PASSAGE_CHARS = {"short": 763, "medium": 7430, "long": 22540}
TARGET_TOKENS = {"short": 256, "medium": 2048, "long": 6144}

# Prompts 0..MEASURE_POOL-1 are used for timed requests, the following WARMUP_POOL for warm-up.
MEASURE_POOL = 128
WARMUP_POOL = 64
POOL = MEASURE_POOL + WARMUP_POOL


@lru_cache(maxsize=1)
def corpus() -> str:
    data = CORPUS_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != CORPUS_SHA256:
        raise RuntimeError(f"corpus checksum mismatch: {digest}")
    return data.decode("utf-8")


def passage(label: str, index: int) -> str:
    """Slice `index` (0 <= index < POOL) of the corpus for the given length label."""
    if not 0 <= index < POOL:
        raise IndexError(f"prompt index {index} outside pool of {POOL}")
    text = corpus()
    n = PASSAGE_CHARS[label]
    stride = (len(text) - n - 200) // POOL
    start = index * stride
    # Start at the beginning of a line so that no prompt opens in the middle of a word.
    nl = text.find("\n", start)
    start = nl + 1 if 0 <= nl < start + 200 else start
    return text[start : start + n].strip()


def messages(label: str, index: int) -> list[dict]:
    user = f"Here is an excerpt from a play:\n\n{passage(label, index)}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_id(label: str, index: int) -> str:
    return f"{label}-{index:03d}"


def manifest() -> dict:
    """Checksums of every prompt, stored with the results so a rerun can prove it used the same inputs."""
    out = {}
    for label in PASSAGE_CHARS:
        h = hashlib.sha256()
        for i in range(POOL):
            h.update(messages(label, i)[1]["content"].encode("utf-8"))
        out[label] = {"passage_chars": PASSAGE_CHARS[label], "pool": POOL, "sha256": h.hexdigest()}
    return out
