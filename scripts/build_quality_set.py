"""Build data/quality/questions.jsonl: 450 four-option questions on a three-step difficulty ladder.

  easy    150 questions from ARC-Easy (test split)        grade-school science
  medium  150 questions from ARC-Challenge (test split)   grade-school science that retrieval methods miss
  hard    150 questions from MMLU (test split, all 57 subjects)  high-school to professional level

Sources are downloaded from the Hugging Face Hub at pinned revisions and sampled with a fixed seed,
so this script always writes the same file. ARC (allenai/ai2_arc) is CC BY-SA 4.0, MMLU (cais/mmlu)
is MIT; see data/quality/README.md.

    python scripts/build_quality_set.py
"""
from __future__ import annotations

import io
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "quality" / "questions.jsonl"
SEED = 20261202
PER_TIER = 150
LETTERS = "ABCD"

ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
SOURCES = {
    "easy": f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REV}/ARC-Easy/test-00000-of-00001.parquet",
    "medium": f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REV}/ARC-Challenge/test-00000-of-00001.parquet",
    "hard": f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REV}/all/test-00000-of-00001.parquet",
}


def fetch(url: str) -> pd.DataFrame:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return pd.read_parquet(io.BytesIO(resp.read()))


def arc_items(df: pd.DataFrame, tier: str, source: str) -> list[dict]:
    items = []
    for row in df.itertuples():
        texts, labels = list(row.choices["text"]), list(row.choices["label"])
        if len(texts) != 4:
            continue
        # A few ARC questions label their options 1-4 instead of A-D.
        key = labels.index(row.answerKey)
        items.append({"id": f"{source}/{row.id}", "tier": tier, "source": source, "subject": "science",
                      "question": row.question.strip(), "choices": [t.strip() for t in texts],
                      "answer": LETTERS[key]})
    return items


def mmlu_items(df: pd.DataFrame) -> list[dict]:
    items = []
    for i, row in enumerate(df.itertuples()):
        choices = [str(c).strip() for c in row.choices]
        if len(choices) != 4:
            continue
        items.append({"id": f"mmlu/{row.subject}/{i}", "tier": "hard", "source": "mmlu",
                      "subject": row.subject, "question": row.question.strip(), "choices": choices,
                      "answer": LETTERS[int(row.answer)]})
    return items


def main() -> None:
    pools = {
        "easy": arc_items(fetch(SOURCES["easy"]), "easy", "arc-easy"),
        "medium": arc_items(fetch(SOURCES["medium"]), "medium", "arc-challenge"),
        "hard": mmlu_items(fetch(SOURCES["hard"])),
    }
    rng = random.Random(SEED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for tier, pool in pools.items():
            pool.sort(key=lambda q: q["id"])
            for q in rng.sample(pool, PER_TIER):
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
            print(f"{tier}: sampled {PER_TIER} of {len(pool)}")


if __name__ == "__main__":
    main()
