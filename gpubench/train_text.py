"""The text of the train-from-scratch module, turned into tokens once (docs/PLAN_TRAIN.md).

    python -m gpubench.train_text --plan configs/plan_train.yaml --text DIR_WITH_THE_TWO_TEXT_FILES --out DIR

Reads the training file and the held-out file named in the plan, makes a tokenizer from the training
file only, and writes under --out:

  tokenizer.json   the tokenizer: a list of word pieces, no stories
  train.bin        every training story as tokens, each followed by the token that ends a story;
                   two bytes a token, low byte first
  valid.bin        the same for the held-out stories
  tokens.json      counts (stories, characters, bytes, tokens), checksums of all files, seconds

It needs no GPU. It ends with code 3 when the text is too short for the plan: fewer tokens than the
main run reads, or fewer held-out tokens than one evaluation reads. With --out already complete for
the same text it does nothing.

The stories are separated in the files by the plan's end-of-story mark. The mark itself is not text
for the tokenizer to learn: every story is given to it on its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import train
from .runner import log

CHUNK = 20_000            # stories turned into tokens at a time


def stories(path: Path, mark: str, block: int = 1 << 24):
    """The stories of a file, one after the other, without the mark and without space around them."""
    left = ""
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        while piece := f.read(block):
            *whole, left = (left + piece).split(mark)
            for story in whole:
                if story := story.strip():
                    yield story
    if left.strip():
        yield left.strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while piece := f.read(1 << 24):
            digest.update(piece)
    return digest.hexdigest()


def make_tokenizer(texts, vocab: int, end: str):
    """Byte-level BPE with `vocab` tokens, one of which is `end`. Any text can be written with it."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[end], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    return tok


def encode_file(tok, path: Path, mark: str, end_id: int, out: Path) -> dict:
    """Write the stories of `path` as tokens to `out` and count what went in."""
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
    counts = {"stories": 0, "characters": 0, "tokens": 0}
    digest = hashlib.sha256()
    t0 = time.time()

    def write(group: list[str], f) -> None:
        ids = np.concatenate([np.asarray(e.ids + [end_id], dtype="<u2") for e in encode(group)])
        data = ids.tobytes()
        f.write(data)
        digest.update(data)
        counts["stories"] += len(group)
        counts["characters"] += sum(len(s) for s in group)
        counts["tokens"] += len(ids)

    with Path(out).open("wb") as f:
        group: list[str] = []
        for story in stories(path, mark):
            group.append(story)
            if len(group) == CHUNK:
                write(group, f)
                group = []
        if group:
            write(group, f)
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "sha256_text": sha256_file(path), **counts,
            "characters_per_token": round(counts["characters"] / max(1, counts["tokens"]), 4),
            "tokens_file": Path(out).name, "sha256": digest.hexdigest(), "encode_s": round(time.time() - t0, 1)}


def prepare(plan: dict, text: Path, out: Path) -> dict:
    """Make the tokenizer and the two token files. Returns what tokens.json holds."""
    import tokenizers

    out.mkdir(parents=True, exist_ok=True)
    files, spec = plan["data"]["files"], plan["tokenizer"]
    for split in ("train", "valid"):
        path, want = text / files[split]["name"], files[split].get("bytes")
        if not path.is_file():
            raise SystemExit(f"no file {files[split]['name']} in the text directory")
        if want is not None and path.stat().st_size != want:
            raise SystemExit(f"{files[split]['name']} has {path.stat().st_size:,} bytes, the plan names {want:,}")
    mark = spec["end_of_story"]
    t0 = time.time()
    log(f"tokenizer: {spec['kind']} with {spec['vocab']:,} tokens, from {files['train']['name']}")
    tok = make_tokenizer(stories(text / files["train"]["name"], mark), spec["vocab"], mark)
    made_s = time.time() - t0
    if tok.get_vocab_size() != spec["vocab"]:
        raise SystemExit(f"the tokenizer has {tok.get_vocab_size():,} tokens, the plan names {spec['vocab']:,}")
    tok.save(str(out / "tokenizer.json"))
    end_id = tok.token_to_id(mark)
    log(f"tokenizer: made in {made_s:.0f} s")
    meta = {"plan": plan["name"], "data": {k: plan["data"].get(k) for k in ("repo", "revision", "licence")},
            "tokenizer": {"kind": spec["kind"], "vocab": spec["vocab"], "end_of_story": mark, "end_id": end_id,
                          "library": f"tokenizers=={tokenizers.__version__}", "made_s": round(made_s, 1),
                          "sha256": sha256_file(out / "tokenizer.json")}}
    for split in ("train", "valid"):
        meta[split] = encode_file(tok, text / files[split]["name"], mark, end_id, out / f"{split}.bin")
        m = meta[split]
        log(f"{split}: {m['stories']:,} stories, {m['tokens']:,} tokens, {m['characters_per_token']:.2f} characters a token, {m['encode_s']:.0f} s")
    b = train.budget(plan)
    meta["needed"] = {"train": b["tokens"] + 1, "valid": b["held_out_tokens"] + 1}
    meta["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "tokens.json").write_text(json.dumps(meta, indent=1))
    return meta


def enough(meta: dict) -> list[str]:
    """What the text is too short for; empty when it is long enough for the plan."""
    return [f"{split}: {meta[split]['tokens']:,} tokens, the plan needs {meta['needed'][split]:,}"
            for split in ("train", "valid") if meta[split]["tokens"] < meta["needed"][split]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=train.PLAN)
    ap.add_argument("--text", type=Path, required=True, help="directory with the two text files of the plan")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    plan = train.load(args.plan)
    done = args.out / "tokens.json"
    if done.exists():
        meta = json.loads(done.read_text())
        same = all(meta[s]["bytes"] == (args.text / plan["data"]["files"][s]["name"]).stat().st_size for s in ("train", "valid"))
        if same and meta["tokenizer"]["vocab"] == plan["tokenizer"]["vocab"]:
            log("tokens: already made")
        else:
            meta = prepare(plan, args.text, args.out)
    else:
        meta = prepare(plan, args.text, args.out)
    short = enough(meta)
    for line in short:
        log(f"STOPPED: {line}")
    return 3 if short else 0


if __name__ == "__main__":
    raise SystemExit(main())
