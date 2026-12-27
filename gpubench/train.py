"""Train a small GPT from scratch: the plan's arithmetic, the model, and the order of the text.

    python -m gpubench.train --show                    # the plan's tables, as docs/PLAN_TRAIN.md prints them
    python -m gpubench.train --show --plan configs/plan_train.yaml

This file holds what the plan needs to be exact, and it runs on any machine. The text is turned
into tokens by gpubench/train_text.py, and the training itself is gpubench/train_run.py;
docs/PLAN_TRAIN.md says what they do and why.

Model     A decoder-only transformer written for this project (`build_model`). `parameters` counts
          its weights from the plan alone, and the tests compare that count with the real model.
          `first_weights` gives it the same first weights on every machine.
Budget    Steps, tokens per step and tokens in all (`budget`).
Order     The training text is cut into pieces of `context` tokens. `window_order` shuffles the
          pieces once with the plan's seed, on the processor, so every card reads the same pieces
          in the same order and no piece twice.
Rate      The learning rate of a step (`learning_rate`).
Levels    The first evaluation at which the held-out loss is at or under a level (`first_reached`).
Jobs      Expected time and charge of every job, from the plan's guesses of the speed (`jobs`).
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "configs" / "plan_train.yaml"
CARDS = {"a40": "A40", "a100": "A100", "h200": "H200"}


def load(path: Path = PLAN) -> dict:
    return yaml.safe_load(Path(path).read_text())


# ---------- the model ----------

def parameters(plan: dict) -> dict:
    """Number of weights of the model, part by part, from the plan alone."""
    m, vocab = plan["model"], plan["tokenizer"]["vocab"]
    d, hidden = m["width"], m["mlp_ratio"] * m["width"]
    attention = (3 * d * d + 3 * d) + (d * d + d)                  # queries, keys and values in one layer; the layer after the heads
    mlp = (d * hidden + hidden) + (hidden * d + d)
    norms = 2 * 2 * d
    parts = {"tokens": vocab * d,                                   # shared with the output layer
             "positions": m["context"] * d,
             "layers": m["layers"] * (attention + mlp + norms),
             "last_norm": 2 * d}
    return {**parts, "all": sum(parts.values())}


def build_model(plan: dict):
    """The model as a torch module. forward(tokens, targets=None) gives (logits, loss)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    m, vocab = plan["model"], plan["tokenizer"]["vocab"]
    d, heads, layers, context = m["width"], m["heads"], m["layers"], m["context"]
    assert d % heads == 0, "the width must divide by the number of heads"

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_a, self.norm_b = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.merge = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.wide, self.narrow = nn.Linear(d, m["mlp_ratio"] * d), nn.Linear(m["mlp_ratio"] * d, d)
            self.drop = nn.Dropout(m["dropout"])

        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = self.qkv(self.norm_a(x)).view(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            seen = F.scaled_dot_product_attention(q, k, v, is_causal=True)       # a position sees itself and what came before
            x = x + self.drop(self.merge(seen.transpose(1, 2).reshape(b, t, d)))
            return x + self.drop(self.narrow(F.gelu(self.wide(self.norm_b(x)))))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens, self.positions = nn.Embedding(vocab, d), nn.Embedding(context, d)
            self.layers = nn.ModuleList(Layer() for _ in range(layers))
            self.last_norm = nn.LayerNorm(d)
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
            for layer in self.layers:                                # what a layer adds starts small, the more layers the smaller
                for out in (layer.merge, layer.narrow):
                    nn.init.normal_(out.weight, std=0.02 / math.sqrt(2 * layers))

        def forward(self, tokens, targets=None):
            t = tokens.shape[1]
            assert t <= context, "longer than the model's context"
            x = self.tokens(tokens) + self.positions(torch.arange(t, device=tokens.device))
            for layer in self.layers:
                x = layer(x)
            logits = F.linear(self.last_norm(x), self.tokens.weight)             # the output layer is the token embedding
            if targets is None:
                return logits, None
            return logits, F.cross_entropy(logits.float().view(-1, vocab), targets.reshape(-1))

    return GPT()


def first_weights(model, plan: dict) -> str:
    """Give the model the first weights of the plan and return their checksum.

    The numbers come from numpy's PCG64 with the plan's seed, on the processor, in the order in which
    the model names its weights. numpy promises the same numbers on every machine, so every card
    starts from the same model bit for bit. Tables and matrices are drawn (standard deviation 0.02;
    the two matrices whose output a layer adds are smaller, the more layers the smaller); biases
    stay 0 and the normalisations stay 1.
    """
    import torch

    layers = plan["model"]["layers"]
    numbers = np.random.Generator(np.random.PCG64(plan.get("seed", 0)))
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if weight.dim() >= 2:
                std = 0.02 / math.sqrt(2 * layers) if name.endswith(("merge.weight", "narrow.weight")) else 0.02
                weight.copy_(torch.from_numpy((numbers.standard_normal(tuple(weight.shape)) * std).astype(np.float32)))
            digest.update(name.encode())
            digest.update(weight.detach().cpu().numpy().astype("<f4").tobytes())
    return digest.hexdigest()


# ---------- the budget, the order of the text, the learning rate ----------

def budget(plan: dict) -> dict:
    t, context = plan["train"], plan["model"]["context"]
    per_step = t["batch"] * context
    held_out = plan["eval"]["batches"] * per_step
    return {"tokens_per_step": per_step, "steps": t["steps"], "tokens": t["steps"] * per_step,
            "windows": t["steps"] * t["batch"], "evaluations": t["steps"] // plan["eval"]["every_steps"],
            "tokens_between_evaluations": plan["eval"]["every_steps"] * per_step, "held_out_tokens": held_out}


def window_order(n_tokens: int, context: int, seed: int) -> np.ndarray:
    """Every piece of `context` tokens that has a next token after it, by its number, shuffled once.

    Piece k is tokens [k * context, (k + 1) * context); its targets are the same tokens moved on by
    one. The shuffle is numpy's PCG64 on the processor, so it does not depend on the card.
    """
    pieces = (n_tokens - 1) // context
    return np.random.Generator(np.random.PCG64(seed)).permutation(pieces)


def batch_windows(order: np.ndarray, step: int, batch: int) -> np.ndarray:
    """The pieces that step `step` (counted from 0) reads. No piece is read twice: past the end is an error."""
    if (step + 1) * batch > len(order):
        raise ValueError(f"step {step} needs {(step + 1) * batch} pieces and the text has {len(order)}")
    return order[step * batch:(step + 1) * batch]


def learning_rate(step: int, plan: dict) -> float:
    """Linear up over the warm-up steps, then half a cosine down to the final ratio at the last step."""
    t = plan["train"]
    top, warm, steps = t["optimizer"]["lr"], t["schedule"]["warmup_steps"], t["steps"]
    if step < warm:
        return top * (step + 1) / warm
    low = top * t["schedule"]["final_lr_ratio"]
    return low + (top - low) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - 1 - warm)))


def first_reached(evaluations: list[dict], level: float) -> dict | None:
    """The first evaluation whose held-out loss is at or under the level, or None."""
    return next((e for e in evaluations if e["loss"] <= level), None)


# ---------- time and charge ----------

def jobs(plan: dict) -> list[dict]:
    """Expected and longest time of every job, and the charge at its partition's rate."""
    est, tokens = plan["estimate"], budget(plan)["tokens"]
    rows = []
    for job in plan["jobs"]:
        card, does = job["card"], job["does"]

        def minutes(speed: float) -> float:
            if does == ["tokenizer"]:
                return est["tokenizer_min"]
            run = tokens / speed / 60 * (1 + est["eval_share"])
            if "main-32bit" in does:
                run *= est["slowdown_32bit"]
            return est["overhead_min"] + run + (est["grid_min"][card] if "grid" in does else 0)

        low, middle, high = est["tokens_per_second"][card]
        rate = plan["rates"][job["partition"]]
        row = {**job, "expected_min": minutes(middle), "slowest_min": minutes(low), "rate": rate,
               "expected_su": minutes(middle) / 60 * rate, "limit_su": job["limit_min"] / 60 * rate}
        if "other_partition" in job:
            other = plan["rates"][job["other_partition"]]
            row.update(other_rate=other, other_expected_su=minutes(middle) / 60 * other, other_limit_su=job["limit_min"] / 60 * other)
        rows.append(row)
    return rows


def parts(plan: dict) -> dict:
    """Expected charge and charge at the time limits, by part; `other` with the dearer partition where a job names one."""
    out: dict[str, dict] = {}
    for row in jobs(plan):
        p = out.setdefault(row["part"], {"expected_su": 0.0, "limit_su": 0.0, "other_expected_su": 0.0, "other_limit_su": 0.0})
        p["expected_su"] += row["expected_su"]
        p["limit_su"] += row["limit_su"]
        p["other_expected_su"] += row.get("other_expected_su", row["expected_su"])
        p["other_limit_su"] += row.get("other_limit_su", row["limit_su"])
    return out


# ---------- tables for the plan document ----------

def clock(minutes: float) -> str:
    minutes = int(round(minutes))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")


def span(pair: list) -> str:
    return f"{pair[0]:g} to {pair[1]:g}"


def model_table(plan: dict) -> str:
    m, p, b = plan["model"], parameters(plan), budget(plan)
    rows = [("Layers, width, heads", f"{m['layers']}, {m['width']}, {m['heads']}"),
            ("Context", f"{m['context']} tokens"),
            ("Vocabulary", f"{plan['tokenizer']['vocab']:,} tokens"),
            ("Weights in the layers", f"{p['layers']:,}"),
            ("Weights of the token table (also the output layer)", f"{p['tokens']:,}"),
            ("Weights of the positions and the last normalisation", f"{p['positions'] + p['last_norm']:,}"),
            ("**All weights**", f"**{p['all']:,}**"),
            ("One step", f"{plan['train']['batch']} sequences of {m['context']} tokens: {b['tokens_per_step']:,} tokens"),
            ("Steps", f"{b['steps']:,}"),
            ("**Tokens read in the run**", f"**{b['tokens']:,}**"),
            ("Evaluations during the run", f"{b['evaluations']}, one every {b['tokens_between_evaluations']:,} tokens, each on the same {b['held_out_tokens']:,} held-out tokens")]
    return "\n".join(["| | |", "|---|---|"] + [f"| {a} | {v} |" for a, v in rows])


def expected_table(plan: dict) -> str:
    lines = ["| | " + " | ".join(CARDS.values()) + " |", "|---|" + "---|" * len(CARDS)]
    for e in plan["expected"]:
        cells = [span(e["all"]) if "all" in e else (span(e[c]) if c in e else "") for c in CARDS]
        lines.append(f"| {e['what']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cost_table(plan: dict) -> str:
    lines = ["| Part | Job | Partition | Expected time | If the card is as slow as the lowest guess | Expected | Time limit | At the limit |", "|---|---|---|---|---|---|---|---|"]
    rows, by_part = jobs(plan), parts(plan)
    for part in by_part:
        for r in (x for x in rows if x["part"] == part):
            lines.append(f"| {part} | {r['id']} | `{r['partition']}` | {clock(r['expected_min'])} | {clock(r['slowest_min'])} | "
                         f"{r['expected_su']:.2f} SU | {clock(r['limit_min'])} | {r['limit_su']:.2f} SU |")
        lines.append(f"| **{part}** | | | | | **{by_part[part]['expected_su']:.2f} SU** | | **{by_part[part]['limit_su']:.2f} SU** |")
    total = {k: sum(p[k] for p in by_part.values()) for k in ("expected_su", "limit_su", "other_expected_su", "other_limit_su")}
    lines.append(f"| **All four** | | | | | **{total['expected_su']:.2f} SU** | | **{total['limit_su']:.2f} SU** |")
    lines.append(f"| with the H200 job in the dearer partition | | | | | {total['other_expected_su']:.2f} SU | | {total['other_limit_su']:.2f} SU |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--show", action="store_true", help="print the tables of the plan document")
    args = ap.parse_args()
    if not args.show:
        ap.error("use --show for the plan's tables; the training is python -m gpubench.train_run")
    plan = load(args.plan)
    print(model_table(plan), expected_table(plan), cost_table(plan), sep="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
