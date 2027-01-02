"""More than one GPU at a time (module B7): the plan and its arithmetic.

Nothing has run on a GPU and nothing is approved. These tests hold the plan document to the plan
file and to the published records it starts from, and try the one claim that can be tried on a
processor: the averaged gradients of equal shares are the gradient of the whole step.
"""
import json
import re
from pathlib import Path

import pytest
import torch
import yaml

from gpubench import multigpu, size, train

ROOT = Path(__file__).resolve().parent.parent
PLAN = multigpu.load()
DOC = (ROOT / "docs" / "PLAN_MULTIGPU.md").read_text()
JOBS = {r["id"]: r for r in multigpu.jobs(PLAN)}
EXPECTED = {e["id"]: e for e in PLAN["expected"]}
TOY = {"model": {"layers": 2, "width": 32, "heads": 4, "context": 16, "mlp_ratio": 4, "dropout": 0.0}, "tokenizer": {"vocab": 24}}


# ---------- what a job is charged ----------

def test_a_job_is_charged_for_every_card_it_holds():
    # one card costs what the earlier modules were charged
    assert {p: multigpu.charge(PLAN, p, 1) for p in train.load()["rates"]} == train.load()["rates"]
    for name, p in PLAN["billing"]["partitions"].items():
        one = multigpu.charge(PLAN, name, 1)
        assert multigpu.charge(PLAN, name, 2) == 2 * one and multigpu.charge(PLAN, name, 4) == 4 * one
        free = multigpu.free_with_a_card(PLAN, name)                                     # what this plan asks for comes with the card
        assert PLAN["ask"]["cores_per_card"] <= free["cores"] and PLAN["ask"]["memory_gib_per_card"] <= free["memory_gib"]
        assert p["cards_per_node"] * free["cores"] <= p["cores_per_node"]
    assert multigpu.charge(PLAN, "gpuA40x4", 2, cores=40) == 1.25                         # the largest of the three, not the cards alone
    assert multigpu.charge(PLAN, "gpuA40x4", 1, memory_gib=125) == 1.0
    assert "asked for 40 cores would be charged as two and a half cards" in DOC and "**the largest of the three products**" in DOC
    with pytest.raises(AssertionError):
        multigpu.charge(PLAN, "gpuA40x4", 5)                                              # a node has four
    assert multigpu.rates_table(PLAN) in DOC


def test_time_and_charge_of_every_job():
    assert list(JOBS) == ["trial", "train-a40x2", "train-a40x4", "split-a40x2", "split-a40x4", "copies-a40x2", "copies-a40x4", "train-a100x2", "split-a100x2"]
    assert [r["id"] for r in JOBS.values() if r["optional"]] == ["copies-a40x4", "train-a100x2", "split-a100x2"]
    parts = PLAN["billing"]["partitions"]
    for r in JOBS.values():
        assert r["expected_min"] < r["slow_min"] <= r["limit_min"] <= parts[r["partition"]]["max_hours"] * 60, r["id"]
        assert r["rate"] == r["cards"] * multigpu.charge(PLAN, r["partition"], 1)
        assert r["expected_su"] == pytest.approx(r["expected_min"] / 60 * r["rate"]) and r["limit_su"] == pytest.approx(r["limit_min"] / 60 * r["rate"])
        assert r["partition"] not in PLAN["billing"]["not_used"] and "interactive" not in r["partition"] and "preempt" not in r["partition"]
        assert r["card"] != "h200" and r["cards"] in (2, 4) and r["cards"] <= parts[r["partition"]]["cards_per_node"] and PLAN["ask"]["nodes"] == 1
    # the main run's time comes from the one-card record: as fast as the middle guess, or as slow as one card
    one = multigpu.one_card("a40")
    fixed = sum(s["min"][0] for s in JOBS["train-a40x4"]["stages"] if "min" in s)
    pieces = sum(PLAN["estimate"]["piece_min"][c["model"]][0] for c in multigpu.pieces(PLAN, 4))
    assert JOBS["train-a40x4"]["expected_min"] == pytest.approx(fixed + pieces + (one["train_s"] / 2.0 + one["eval_s"]) / 60)
    assert one["train_s"] / 60 == pytest.approx(23.3, abs=0.05) and one["end_loss"] == pytest.approx(1.416, abs=0.0005)
    assert multigpu.one_card("a100")["train_s"] < one["train_s"]
    # the recommendation, the ceiling and the report
    rec, opt = multigpu.totals(PLAN), multigpu.totals(PLAN, optional=True)
    assert rec["jobs"] == 6 and opt["jobs"] == 3
    assert rec["expected_su"] < PLAN["report_at_su"] < rec["limit_su"] < PLAN["ceiling_su"]
    assert PLAN["ceiling_su"] - rec["limit_su"] >= JOBS["split-a40x2"]["limit_su"]       # room for the dearest 2-card job a second time
    assert rec["expected_su"] < multigpu.charge(PLAN, "gpuH200x8", 4) < PLAN["ceiling_su"] < multigpu.charge(PLAN, "gpuH200x8-interactive", 4)
    assert multigpu.charge(PLAN, "gpuA100x4", 4) > multigpu.charge(PLAN, "gpuH200x8", 1)  # why four A100s are left out
    assert multigpu.cost_table(PLAN) in DOC
    assert f"ceiling for the module: {PLAN['ceiling_su']} SU" in DOC and f"come to {rec['limit_su']:.2f} SU" in DOC
    assert f"**At {PLAN['report_at_su']} SU the work\n  stops for a report.**" in DOC
    assert f"| **{rec['expected_su']:.2f} SU** | **{rec['limit_su']:.2f} SU** |" in DOC


# ---------- part a ----------

def test_the_cards_together_read_what_one_card_read():
    base = train.load()
    order = train.window_order(5000 * base["model"]["context"] + 1, base["model"]["context"], base["seed"])
    seen = []
    for step in range(0, 70, 7):
        windows = train.batch_windows(order, step, base["train"]["batch"])
        for cards in PLAN["train"]["counts"]:
            dealt = multigpu.shares(windows, cards)
            assert len(dealt) == cards and {len(s) for s in dealt} == {base["train"]["batch"] // cards}
            assert [w for s in dealt for w in s] == list(windows)                        # the same pieces, in the same order
        seen += list(windows)
    assert len(set(seen)) == len(seen)
    with pytest.raises(AssertionError):
        multigpu.shares(list(range(64)), 3)
    assert PLAN["train"]["pieces"]["whole_step"] == base["train"]["batch"]


def test_the_average_of_the_shares_gradients_is_the_whole_step_s():
    torch.manual_seed(0)
    model = train.build_model(TOY).double()
    text = torch.randint(0, 24, (64, 17))
    tokens, targets = text[:, :-1], text[:, 1:]

    def gradient(rows) -> torch.Tensor:
        model.zero_grad()
        model(tokens[rows], targets[rows])[1].backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    whole = gradient(list(range(64)))
    for cards in PLAN["train"]["counts"]:
        mean = torch.stack([gradient(s) for s in multigpu.shares(list(range(64)), cards)]).mean(0)
        assert (mean - whole).norm() / whole.norm() < 1e-9
    uneven = torch.stack([gradient(list(range(48))), gradient(list(range(48, 64)))]).mean(0)       # unequal shares would not be the same training
    assert (uneven - whole).norm() / whole.norm() > 1e-3
    assert PLAN["train"]["stop"]["gradient_differs_above"] == 1e-4


def test_the_timed_pieces():
    two, four = multigpu.pieces(PLAN, 2), multigpu.pieces(PLAN, 4)
    assert len(two) == 10 and len(four) == 15 and all(c["cards"] <= 2 for c in two)
    main = lambda n: {"model": "small", "path": "several", "cards": n, "per_card": 64 // n}      # noqa: E731
    assert main(2) in two and main(2) in four and main(4) in four and main(4) not in two
    assert {"model": "small", "path": "several", "cards": 2, "per_card": 64} in two and {"model": "small", "path": "several", "cards": 2, "per_card": 64} in four
    for cells in (two, four):
        assert len({json.dumps(c, sort_keys=True) for c in cells}) == len(cells)
        for c in (c for c in cells if c["path"] == "several" and c["cards"] * c["per_card"] == 64):
            assert {**c, "path": "plain", "cards": 1} in cells                           # one card alone with a share of that size
        assert not any(c["model"] == "large" and c["per_card"] > 64 for c in cells)
    assert multigpu.pieces_table(PLAN) in DOC
    # the larger model: timed, never trained
    big, small = train.parameters(multigpu.larger(PLAN)), train.parameters(train.load())
    assert big["all"] == 91_740_672 and small["all"] == 29_676_544
    assert multigpu.larger(PLAN)["model"]["context"] == train.load()["model"]["context"]
    assert multigpu.model_table(PLAN) in DOC and "| 119 | 367 |" in multigpu.model_table(PLAN)
    assert "So the\nplan does not train a larger model." in DOC
    # the numbers of the argument are the train module's records
    p64, p16 = multigpu.timed_piece("a40", 64), multigpu.timed_piece("a40", 16)
    assert f"takes {p64['step_s_median'] * 1000:.0f} ms" in DOC and f"sequences at {p16['step_s_median'] * 1000:.0f} ms, {p16['tok_s'] / p64['tok_s']:.2f} of the speed" in DOC
    assert EXPECTED["a_share_16"]["range"][0] <= p16["tok_s"] / p64["tok_s"] <= EXPECTED["a_share_16"]["range"][1]


def test_the_same_result_is_judged_against_the_one_card_records():
    runs = json.loads(multigpu.TRAINED.read_text())["runs"]
    stop = PLAN["train"]["stop"]
    at = stop["loss_at_step"]
    for name, run in runs.items():
        assert stop["first_loss"][0] < run["first_loss"] < stop["first_loss"][1], name
        evals = [json.loads(line) for line in (ROOT / "results" / "raw_train" / name / "main" / "evals.jsonl").read_text().splitlines()]
        loss = next(e["loss"] for e in evals if e["step"] == at["step"])
        assert at["within"][0] < loss < at["within"][1], name                            # every one-card run would have passed
    same = {k: runs[k]["final"]["loss"] for k in ("a40", "a100", "h200", "a40-again")}
    spread = max(same.values()) - min(same.values())
    assert spread < EXPECTED["a_end_loss"]["range"][1] < PLAN["train"]["same_result"]["end_loss_within"]
    assert f"ended {abs(same['a40'] - same['a40-again']):.4f} apart" in DOC and f"within {spread:.4f} of each other" in DOC
    # allocation: every card is charged, so the range follows from the speed-up
    for n in (2, 4):
        low, high = EXPECTED[f"a_split_{n}"]["range"]
        assert EXPECTED[f"a_su_{n}"]["range"] == [pytest.approx(n / high, abs=0.05), pytest.approx(n / low, abs=0.07)]
        assert EXPECTED[f"a_su_{n}"]["range"][0] > 1
        assert low <= PLAN["estimate"]["main_speedup"]["a40"][n] <= high
    assert "in allocation, more cards never make the same run cheaper" in DOC


# ---------- part b ----------

def test_the_room_a_cut_model_leaves():
    models = yaml.safe_load(multigpu.MODELS.read_text())["models"]
    assert models[PLAN["split"]["model"]]["bits"] == 16 and models[PLAN["split"]["four_bit"]]["bits"] == 4
    # on one card the arithmetic is the size module's own
    mine = multigpu.room(PLAN, "h200", 1)["tokens"][1]
    theirs = next(r for r in size.fit(models, PLAN["split"]["max_model_len"], PLAN["split"]["long_tokens"]) if r["model"] == PLAN["split"]["model"])["cards"]["h200"]["tokens"]
    assert mine == theirs
    h200, four_bit = multigpu.measured(16, "h200"), multigpu.measured(4, "a40")
    assert abs(mine / h200["tokens"] - 1) < 0.01 and h200["right"] == 414
    assert multigpu.room(PLAN, "a40", 1)["tokens"] == [0, 0]                              # one A40 does not hold it
    two, four, edge = multigpu.room(PLAN, "a40", 2), multigpu.room(PLAN, "a40", 4), multigpu.room(PLAN, "a100", 2)
    for r, e in ((two, "b_room_2"), (four, "b_room_4")):
        assert EXPECTED[e]["range"][0] <= r["tokens"][0] <= r["tokens"][1] <= EXPECTED[e]["range"][1]
    assert two["long_at_once"][1] < four_bit["long_at_once"] and four["tokens"][0] > h200["tokens"]
    assert 1 <= edge["tokens"][0] / PLAN["split"]["max_model_len"] < 1.01                 # two A100s: on the edge
    assert EXPECTED["b_weights_2"]["range"][0] <= two["weights_per_card_gib"] <= EXPECTED["b_weights_2"]["range"][1]
    assert 40 % 2 == 0 and 40 % 4 == 0 and PLAN["split"]["counts"] == [2, 4]              # the model's attention heads divide by the cards
    assert multigpu.room_table(PLAN) in DOC and "**Two A100s are on the edge.**" in DOC


def test_when_a_cut_model_buys_nothing():
    h200, a40 = multigpu.measured(16, "h200")["tok_s"]["short/64"], multigpu.measured(4, "a40")["tok_s"]["short/64"]
    assert multigpu.per_million(h200, 3.0) == pytest.approx(0.438, abs=0.001) and multigpu.per_million(a40, 0.5) < multigpu.per_million(h200, 3.0)
    two, four = multigpu.break_even(PLAN)
    assert two["as_h200"] == pytest.approx(h200 / 3) and four["as_h200"] == pytest.approx(2 * h200 / 3) and two["as_4bit"] == pytest.approx(2 * a40)
    assert multigpu.per_million(two["as_h200"], two["su_per_hour"]) == pytest.approx(multigpu.per_million(h200, 3.0))
    assert multigpu.token_table(PLAN) in DOC and f"fewer than {two['as_h200']:,.0f} tokens a second" in DOC
    # the expected speeds are ratios to these records, and include the case that buys nothing
    low, high = EXPECTED["b_h200_64"]["range"]
    assert low * h200 < two["as_h200"] < high * h200
    cells = yaml.safe_load((ROOT / "configs" / "plan_size_h200.yaml").read_text())
    assert cells["max_model_len"] == PLAN["split"]["max_model_len"] and set(PLAN["split"]["short_cells"]) <= set(multigpu.measured(16, "h200")["tok_s"])
    assert PLAN["split"]["answers"]["stop_below"] == cells["compare"]["expected"]["right"]["qwen2.5-32b"][0]


# ---------- part c ----------

def test_twice_the_cards_at_twice_the_rate():
    cap = json.loads((ROOT / "results" / "capacity" / "a40" / "report.json").read_text())
    kept, broke = round(cap["kept_rate"]), round(cap["broke_rate"])
    rates = PLAN["copies"]["rates"]
    assert (kept, broke) == (10, 12) and kept in rates["one"] and broke in rates["one"] and EXPECTED["c_one"]["range"] == [kept, kept]
    for name, n in (("two", 2), ("four", 4)):
        assert rates[name] == sorted(rates[name]) and {n * r for r in rates["one"]} <= set(rates[name])
        low, high = EXPECTED[f"c_{name}"]["range"]
        assert low < n < high and n * broke / kept > high                                 # the step that should break is outside the range
    promise = yaml.safe_load((ROOT / PLAN["copies"]["promise"]).read_text())["promise"]
    assert promise == cap["promise"]
    assert f"kept at {kept} requests a second and broken at {broke}" in DOC


# ---------- the document ----------

def test_the_document_prints_the_plan_s_own_tables_and_ranges():
    for part in "abc":
        assert multigpu.expected_table(PLAN, part) in DOC
    assert len(EXPECTED) == len(PLAN["expected"]) == 31 and all(e["range"][0] <= e["range"][1] and e["part"] in "abc" for e in PLAN["expected"])
    for heading in ("## The gaps this closes", "## What a job with several cards is charged", "## What is varied and what is held fixed", "## What is recorded",
                    "## What is expected, so that the result can be compared with it", "## Checks that stop a run", "## Time and allocation estimate",
                    "### Does the H200 belong in this module", "## The queue", "## To check first", "## Limits, stated beforehand", "## Open points for the decision"):
        assert heading in DOC, heading


def test_nothing_is_claimed_before_it_has_run():
    assert "**nothing is approved, nothing is submitted, nothing has run.**" in DOC
    assert "These are expectations, not results." in DOC and "this plan tunes nothing" in DOC
    for limit in ("**One node.**", "**One run per setting.**", "**A small model in part a.**", "**No price in money.** This project has no hourly price for these cards."):
        assert limit in DOC
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B7 |"))
    assert "| planned |" in row and "PLAN_MULTIGPU.md" in row and "nothing run" in row
    road = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())
    assert "More than one GPU at a time" in road["also_planned"]
    assert not (ROOT / "results" / "raw_multigpu").exists() and not (ROOT / "docs" / "multigpu.html").exists()
    # no names of people, accounts, machines or places in what is new
    new = DOC + (ROOT / "configs" / "plan_multigpu.yaml").read_text() + (ROOT / "gpubench" / "multigpu.py").read_text()
    assert not re.search(r"/projects/|/work/hdd|gpu[a-e][0-9]{2,3}\b|/Users/|/private/|\b[0-9]{12}\b|@gmail|dt-login|-delta-gpu", new)
