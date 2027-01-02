"""More than one GPU at a time (module B7): the plan's arithmetic.

    python -m gpubench.multigpu --show        # the tables of docs/PLAN_MULTIGPU.md

What a job with several cards is charged, how a step of the one-card training run is dealt to the
cards, how much room a model leaves when it is cut across cards, and the time and charge of every
job. Nothing here runs on a GPU, and nothing of the plan has run: the code that trains on several
cards, the job scripts and the report are written after the plan is approved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from gpubench import size, train

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "configs" / "plan_multigpu.yaml"
MODELS = ROOT / "configs" / "models_size.yaml"
TRAINED = ROOT / "results" / "raw_train" / "report.json"
GIB = 2**30


def load(path: Path = PLAN) -> dict:
    return yaml.safe_load(path.read_text())


# ---------- what a job is charged ----------

def charge(plan: dict, partition: str, cards: int, cores: int | None = None, memory_gib: float | None = None) -> float:
    """SU per hour: the largest of the three products, as the cluster's MAX_TRES rule charges."""
    p, ask = plan["billing"]["partitions"][partition], plan["ask"]
    cores = ask["cores_per_card"] * cards if cores is None else cores
    memory_gib = ask["memory_gib_per_card"] * cards if memory_gib is None else memory_gib
    assert cards <= p["cards_per_node"] and cores <= p["cores_per_node"] and memory_gib <= p["memory_gib_per_node"], "more than one node has"
    return max(cores * p["per_core"], memory_gib * p["per_gib"], cards * p["per_card"]) / 1000


def free_with_a_card(plan: dict, partition: str) -> dict:
    """Cores and memory that cost no more than the card they come with."""
    p = plan["billing"]["partitions"][partition]
    return {"cores": p["per_card"] / p["per_core"], "memory_gib": p["per_card"] / p["per_gib"]}


# ---------- part a: the step of the one-card run, dealt to the cards ----------

def shares(windows, cards: int) -> list:
    """Card k reads the k-th equal share of the step's pieces of text, in the one-card run's order."""
    n = len(windows)
    assert n % cards == 0, "the step does not divide by the number of cards"
    return [windows[k * n // cards:(k + 1) * n // cards] for k in range(cards)]


def larger(plan: dict) -> dict:
    """The plan of the train module with the larger model in place of its own."""
    base = train.load()
    return {**base, "model": {**base["model"], **plan["train"]["larger_model"]}}


def pieces(plan: dict, cards: int) -> list[dict]:
    """The timed pieces of a job with this many cards. `path` is the plain one-card code or the code for several cards."""
    p = plan["train"]["pieces"]
    counts = [n for n in plan["train"]["counts"] if n <= cards]
    out = []
    for model in ("small", "large"):
        out += [{"model": model, "path": "plain", "cards": 1, "per_card": p["whole_step"] // n} for n in counts]
        out += [{"model": model, "path": "several", "cards": n, "per_card": p["whole_step"] // n} for n in counts if n > 1 or model == "small"]
        if model == "small":
            out += [{"model": model, "path": "several", "cards": n, "per_card": p["full_share"]} for n in counts if n > 1]
            out.append({"model": model, "path": "several", "cards": cards, "per_card": p["large_share"]})
        else:
            out.append({"model": model, "path": "several", "cards": cards, "per_card": p["full_share"]})
    return out


def one_card(run: str) -> dict:
    """Seconds of the one-card run in the published records of the train module."""
    r = json.loads(TRAINED.read_text())["runs"][run]
    return {"train_s": r["train_s"], "eval_s": r["eval_s"], "tok_s": r["tok_s"], "end_loss": r["final"]["loss"], "su": r["su"]}


def timed_piece(card: str, batch: int) -> dict:
    """The train module's timed piece with the main run's setting and this many sequences, from its published records."""
    cells = json.loads(TRAINED.read_text())["cells"][card]
    return next(c for c in cells if c["precision"] == "mixed" and c["compiled"] and c["batch"] == batch)


# ---------- part b: a model cut across cards ----------

def room(plan: dict, card: str, cards: int) -> dict:
    """Room for conversations when the 16-bit model is cut across `cards` cards of one kind.

    The size module's arithmetic, per card: the server's budget on a card, less that card's share of
    the weight files, less what was neither weights nor room in the published 7B runs. The low
    figure takes twice that last amount on every card, for what a server on several cards may keep.
    """
    models = yaml.safe_load(MODELS.read_text())["models"]
    m, base, c = models[plan["split"]["model"]], models[size.BASE], size.cards()[card]
    kept = c["budget_gib"] - base["download_gb"] * 1e9 / GIB - c["base_tokens"] * base["kv_bytes_per_token"] / GIB
    weights = m["download_gb"] * 1e9 / GIB

    def tokens(kept_per_card: float) -> int:
        return max(0, int((cards * (c["budget_gib"] - kept_per_card) - weights) * GIB / m["kv_bytes_per_token"]))

    low, high = tokens(2 * kept), tokens(kept)
    need, long = plan["split"]["max_model_len"], plan["split"]["long_tokens"]
    return {"card": card, "cards": cards, "budget_gib": c["budget_gib"], "weights_per_card_gib": weights / cards, "kept_gib": kept,
            "tokens": [low, high], "long_at_once": [low // long, high // long], "full_length": [low // need, high // need]}


def measured(bits: int, card: str) -> dict:
    """The 32B model in the published records of the size module: speeds, room, right answers."""
    rep = json.loads((ROOT / "results" / "raw_size" / f"{bits}bit" / card / "report.json").read_text())
    v = next(v for v in rep["variants"] if "32b" in v["model"])
    right = next(s["correct_after"] for s in rep["steps"] if s["to"] == v["model"])
    return {"tok_s": {k: c["tok_s"] for k, c in v["cells"].items()}, "tokens": v["cache_tokens"], "long_at_once": v["long_at_once"],
            "weights_gib": v["weights_gib"], "startup_s": v["startup_s"], "right": right}


def per_million(tok_s: float, su_per_hour: float) -> float:
    """SU for a million output tokens at this speed."""
    return su_per_hour / (tok_s * 3600) * 1e6


def break_even(plan: dict, cell: str = "short/64") -> list[dict]:
    """The speed several A40s need so that a token costs no more allocation than on what is already measured."""
    h200, four_bit = measured(16, "h200")["tok_s"][cell], measured(4, "a40")["tok_s"][cell]
    rows = []
    for n in plan["split"]["counts"]:
        rate = charge(plan, "gpuA40x4", n)
        rows.append({"cards": n, "su_per_hour": rate,
                     "as_h200": h200 * rate / charge(plan, "gpuH200x8", 1),
                     "as_h200_interactive": h200 * rate / charge(plan, "gpuH200x8-interactive", 1),
                     "as_4bit": four_bit * rate / charge(plan, "gpuA40x4", 1)})
    return rows


# ---------- time and charge ----------

def jobs(plan: dict) -> list[dict]:
    """Expected and slow time of every job, and its charge: every card it holds, for every minute."""
    est, rows = plan["estimate"], []
    for job in plan["jobs"]:
        card = plan["billing"]["partitions"][job["partition"]]["card"]
        expected = slow = 0.0
        for stage in job["stages"]:
            if stage["what"] == "pieces":
                cells = pieces(plan, job["cards"])
                a, b = (sum(est["piece_min"][c["model"]][i] for c in cells) for i in (0, 1))
            elif stage["what"] == "main":
                base = one_card(job.get("base_run", plan["train"]["base_run"]))
                a = (base["train_s"] / est["main_speedup"][card][job["cards"]] + base["eval_s"]) / 60
                b = (base["train_s"] + base["eval_s"]) / 60           # as slow as one card: below that the main run is not started
            else:
                a, b = stage["min"]
            expected, slow = expected + a, slow + b
        rate = charge(plan, job["partition"], job["cards"])
        rows.append({**job, "card": card, "optional": job.get("optional", False), "expected_min": expected, "slow_min": slow, "rate": rate,
                     "expected_su": expected / 60 * rate, "limit_su": job["limit_min"] / 60 * rate})
    return rows


def totals(plan: dict, optional: bool = False) -> dict:
    rows = [r for r in jobs(plan) if r["optional"] == optional]
    return {"jobs": len(rows), "expected_su": sum(r["expected_su"] for r in rows), "limit_su": sum(r["limit_su"] for r in rows)}


# ---------- tables for the plan document ----------

clock = train.clock


def span(pair: list) -> str:
    low, high = (f"{v:,}" if isinstance(v, int) and v >= 10000 else f"{v:g}" for v in pair)
    return low if low == high else f"{low} to {high}"

SHORT = {"a40": "A40", "a100": "A100", "h200": "H200"}


def rates_table(plan: dict) -> str:
    lines = ["| Partition | Card | Nodes | Cards on a node | One card, SU an hour | 2 cards | 4 cards | Cores and memory that come with a card |", "|---|---|---|---|---|---|---|---|"]
    for name, p in plan["billing"]["partitions"].items():
        free = free_with_a_card(plan, name)
        lines.append(f"| `{name}` | {SHORT[p['card']]} | {p['nodes']} | {p['cards_per_node']} | {charge(plan, name, 1):g} | {charge(plan, name, 2):g} | "
                     f"{charge(plan, name, 4):g} | {free['cores']:g} cores, {free['memory_gib']:g} GiB |")
    return "\n".join(lines)


def pieces_table(plan: dict) -> str:
    names = {"small": "small", "large": "larger"}
    lines = ["| Model | Code | Cards | Sequences on each card | Sequences in the step | In the 2-card job | In the 4-card job |", "|---|---|---|---|---|---|---|"]
    two, four = pieces(plan, 2), pieces(plan, 4)
    for c in four + [c for c in two if c not in four]:
        lines.append(f"| {names[c['model']]} | {'one card, as in the train module' if c['path'] == 'plain' else 'several cards'} | {c['cards']} | {c['per_card']} | "
                     f"{c['cards'] * c['per_card']} | {'yes' if c in two else ''} | {'yes' if c in four else ''} |")
    return "\n".join(lines)


def model_table(plan: dict) -> str:
    base, big = train.load(), larger(plan)
    a, b = train.parameters(base), train.parameters(big)
    rows = [("Layers, width, heads", *(f"{p['model']['layers']}, {p['model']['width']}, {p['model']['heads']}" for p in (base, big))),
            ("All weights", f"{a['all']:,}", f"{b['all']:,}"),
            ("One gradient in 32-bit numbers, MB", f"{a['all'] * 4 / 1e6:.0f}", f"{b['all'] * 4 / 1e6:.0f}"),
            ("Used for", "the main run and the timed pieces", "timed pieces only")]
    return "\n".join(["| | The model of the train module | The larger model |", "|---|---|---|"] + [f"| {x} | {y} | {z} |" for x, y, z in rows])


def room_table(plan: dict) -> str:
    need = plan["split"]["max_model_len"]
    lines = [f"| Cards | Budget on a card, GiB | Weights on a card, GiB | Room for conversations, tokens | Long conversations at once | Requests of the full {need:,} tokens that fit |", "|---|---|---|---|---|---|"]
    for card in ("a40", "a100"):
        for n in plan["split"]["counts"]:
            r = room(plan, card, n)
            lines.append(f"| {n} x {SHORT[card]} | {r['budget_gib']:.2f} | {r['weights_per_card_gib']:.2f} | {r['tokens'][0]:,} to {r['tokens'][1]:,} | "
                         f"{r['long_at_once'][0]} to {r['long_at_once'][1]} | {r['full_length'][0]} to {r['full_length'][1]} |")
    h, a = measured(16, "h200"), measured(4, "a40")
    lines.append(f"| measured: one H200, 16-bit | {size.cards()['h200']['budget_gib']:.2f} | {h['weights_gib']:.2f} | {h['tokens']:,} | {h['long_at_once']} | {h['tokens'] // need} |")
    lines.append(f"| measured: one A40, 4-bit | {size.cards()['a40']['budget_gib']:.2f} | {a['weights_gib']:.2f} | {a['tokens']:,} | {a['long_at_once']} | {a['tokens'] // need} |")
    return "\n".join(lines)


def token_table(plan: dict) -> str:
    cell = "short/64"
    h, a40, a100 = measured(16, "h200")["tok_s"][cell], measured(4, "a40")["tok_s"][cell], measured(4, "a100")["tok_s"][cell]
    rows = [("one H200, 16-bit", "gpuH200x8", h), ("the same in the partition where H200 jobs have started", "gpuH200x8-interactive", h),
            ("one A40, 4-bit", "gpuA40x4", a40), ("one A100, 4-bit", "gpuA100x4", a100)]
    lines = ["| Measured, 64 short requests at once | Output tokens a second | SU an hour | SU for a million tokens |", "|---|---|---|---|"]
    lines += [f"| {what} | {speed:,.0f} | {charge(plan, part, 1):g} | {per_million(speed, charge(plan, part, 1)):.2f} |" for what, part, speed in rows]
    for r in break_even(plan):
        lines.append(f"| **{r['cards']} A40s, 16-bit: not measured** | as cheap a token as the H200 from {r['as_h200']:,.0f}; as the 4-bit model on one A40 from {r['as_4bit']:,.0f} | {r['su_per_hour']:g} | |")
    return "\n".join(lines)


def expected_table(plan: dict, part: str) -> str:
    return "\n".join(["| | Expected |", "|---|---|"] + [f"| {e['what']} | {span(e['range'])} |" for e in plan["expected"] if e["part"] == part])


def cost_table(plan: dict) -> str:
    lines = ["| Part | Job | Partition | Cards | SU an hour | Expected time | If every stage is slow | Expected | Time limit | At the limit |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = jobs(plan)
    for optional in (False, True):
        for r in (x for x in rows if x["optional"] == optional):
            lines.append(f"| {r['part']} | {r['id']} | `{r['partition']}` | {r['cards']} | {r['rate']:g} | {clock(r['expected_min'])} | {clock(r['slow_min'])} | "
                         f"{r['expected_su']:.2f} SU | {clock(r['limit_min'])} | {r['limit_su']:.2f} SU |")
        t = totals(plan, optional)
        lines.append(f"| **{'The three optional jobs' if optional else 'The recommendation'}** | | | | | | | **{t['expected_su']:.2f} SU** | | **{t['limit_su']:.2f} SU** |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--show", action="store_true", help="print the tables of the plan document")
    args = ap.parse_args()
    if not args.show:
        ap.error("use --show for the plan's tables; nothing else is written yet")
    plan = load(args.plan)
    print(rates_table(plan), model_table(plan), pieces_table(plan), room_table(plan), token_table(plan),
          *(expected_table(plan, p) for p in "abc"), cost_table(plan), sep="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
