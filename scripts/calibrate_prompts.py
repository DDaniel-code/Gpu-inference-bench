"""Report how many tokens each prompt length has under each model's tokenizer.

Downloads only `tokenizer.json` and `tokenizer_config.json` (a few MB, no weights) and renders the
chat template by hand in ChatML form, which Qwen2.5 and Hermes 3 use; for Granite the count is an
approximation of the template overhead. Run this after changing PASSAGE_CHARS in gpubench/prompts.py.

    python scripts/calibrate_prompts.py
"""
from __future__ import annotations

import statistics
import sys
import urllib.request
from pathlib import Path

import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench import prompts  # noqa: E402

CACHE = ROOT / ".venv" / "tokenizer-cache"


def tokenizer(repo: str, revision: str) -> Tokenizer:
    path = CACHE / repo.replace("/", "__") / revision / "tokenizer.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json"
        urllib.request.urlretrieve(url, path)
    return Tokenizer.from_file(str(path))


def chatml(messages: list[dict]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n"


def main() -> None:
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    for name, m in models.items():
        tok = tokenizer(m["repo"], m["revision"])
        for label in prompts.PASSAGE_CHARS:
            counts = [
                len(tok.encode(chatml(prompts.messages(label, i)), add_special_tokens=False).ids)
                for i in range(0, prompts.POOL, 4)
            ]
            print(
                f"{name:22s} {label:7s} target {prompts.TARGET_TOKENS[label]:5d}  "
                f"mean {statistics.mean(counts):7.1f}  min {min(counts):5d}  max {max(counts):5d}"
            )


if __name__ == "__main__":
    main()
