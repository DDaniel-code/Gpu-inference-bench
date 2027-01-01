"""The train-from-scratch module: the plan, its arithmetic, the model, the order of the text.

Nothing has run on a GPU. The model is tried here at toy size only; tests/test_train_run.py runs
the whole way from text to records at that size.
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from gpubench import train

ROOT = Path(__file__).resolve().parent.parent
PLAN = train.load()
DOC = (ROOT / "docs" / "PLAN_TRAIN.md").read_text()
TOY = {"model": {"layers": 2, "width": 32, "heads": 4, "context": 16, "mlp_ratio": 4, "dropout": 0.0}, "tokenizer": {"vocab": 24}}


# ---------- the plan ----------

def test_the_model_and_the_budget_of_the_plan():
    p, b = train.parameters(PLAN), train.budget(PLAN)
    assert p["all"] == 29_676_544 == p["tokens"] + p["positions"] + p["layers"] + p["last_norm"]
    assert (b["tokens_per_step"], b["steps"], b["tokens"], b["windows"]) == (32_768, 12_000, 393_216_000, 768_000)
    assert b["evaluations"] == 48 and b["held_out_tokens"] == 1_048_576
    # under one pass over the text, at every number of tokens the plan expects the file to have
    tokens = next(e for e in PLAN["expected"] if e["id"] == "tokens")["all"]
    assert b["tokens"] < tokens[0] * 1e6
    size = PLAN["data"]["files"]["train"]["bytes"]
    assert 3.5 < size / (tokens[1] * 1e6) and size / (tokens[0] * 1e6) < 4.5          # 3.6 to 4.4 characters per token, as the plan says
    # a token fits the two bytes it is stored in; the first loss of a model that knows nothing
    assert PLAN["tokenizer"]["vocab"] <= 2**16
    low, high = PLAN["stop"]["first_loss"]
    assert low < math.log(PLAN["tokenizer"]["vocab"]) < high and f"{math.log(PLAN['tokenizer']['vocab']):.2f}" == "9.01"
    assert PLAN["eval"]["levels"] == sorted(PLAN["eval"]["levels"], reverse=True) and PLAN["stop"]["loss_at_step"]["above"] > PLAN["eval"]["levels"][0]
    # the main run's setting is one of the timed cells
    main = {"precision": PLAN["train"]["precision"], "compile": PLAN["train"]["compile"], "batch": PLAN["train"]["batch"]}
    assert PLAN["grid"]["cells"].count(main) == 1 and len(PLAN["grid"]["cells"]) == 6


def test_the_text_is_pinned_and_its_licence_is_named():
    d = PLAN["data"]
    assert re.fullmatch(r"[0-9a-f]{40}", d["revision"]) and d["licence"] == "cdla-sharing-1.0"
    for needle in (d["repo"], d["revision"], "CDLA-Sharing-1.0", d["files"]["train"]["name"], f"{d['files']['train']['bytes']:,}",
                   d["files"]["valid"]["name"], f"{d['files']['valid']['bytes']:,}", "arXiv:2305.07759", "GPT-3.5 and GPT-4"):
        assert needle in DOC, needle
    assert "The stories themselves are not\n  copied into this repository" in DOC
    assert not list(ROOT.rglob("TinyStories*"))                                       # and they are not


def test_time_and_charge_of_every_job():
    rows = {r["id"]: r for r in train.jobs(PLAN)}
    assert list(rows) == ["prepare", "a40", "a100", "h200", "a40-again", "a40-32bit"]
    for r in rows.values():
        assert r["expected_min"] <= r["slowest_min"] <= r["limit_min"], r["id"]         # the time limit covers the lowest guess of the speed
        assert r["expected_su"] == pytest.approx(r["expected_min"] / 60 * PLAN["rates"][r["partition"]])
        assert r["partition"] != "gpuA40x4-interactive" and "preempt" not in r["partition"]
    assert rows["a40"]["limit_su"] == 1.0 and rows["a100"]["limit_su"] == 1.25 and rows["h200"]["limit_su"] == 3.0 and rows["h200"]["other_limit_su"] == 6.0
    assert rows["h200"]["limit_min"] <= 60                                              # the dearer partition allows one hour
    # the rates are those the size module read from the partitions
    earlier = (ROOT / "docs" / "PLAN_SIZE.md").read_text()
    assert "A40 0.5 SU (`gpuA40x4`), A100 1.0 SU (`gpuA100x4`), H200 3.0 SU (`gpuH200x8`) or 6.0 SU\n(`gpuH200x8-interactive`" in earlier
    assert PLAN["rates"] == {"gpuA40x4": 0.5, "gpuA100x4": 1.0, "gpuH200x8": 3.0, "gpuH200x8-interactive": 6.0}
    by_part = train.parts(PLAN)
    assert list(by_part) == ["A", "B", "C", "D"]
    dearest = sum(p["other_limit_su"] for p in by_part.values())
    assert dearest < PLAN["report_at_su"] * 1.5 and dearest < PLAN["ceiling_su"] and PLAN["report_at_su"] < PLAN["ceiling_su"]
    assert f"come to {dearest:.2f} SU" in DOC and f"ceiling for the module: {PLAN['ceiling_su']} SU" in DOC


def test_the_document_prints_the_plan_s_own_tables():
    for table in (train.model_table(PLAN), train.expected_table(PLAN), train.cost_table(PLAN)):
        assert table in DOC
    assert all(len(e.get("all", [0, 1])) == 2 and all(pair[0] <= pair[1] for k, pair in e.items() if k in ("all", *train.CARDS)) for e in PLAN["expected"])
    assert len({e["id"] for e in PLAN["expected"]}) == len(PLAN["expected"]) == 15
    by = {e["id"]: e for e in PLAN["expected"]}
    assert f"no more than {by['between_cards']['all'][1]:g} nats between any two cards" in DOC and f"one card: {by['again']['a40'][1]:g}, part C" in DOC
    for cell in PLAN["grid"]["cells"]:
        assert f"| {cell['precision']} | {'yes' if cell['compile'] else 'no'} | {cell['batch']} |" in DOC
    for level in PLAN["eval"]["levels"]:
        assert f"{level:g}" in DOC


def test_nothing_is_claimed_before_it_has_run():
    assert "all four parts were approved on 2026-12-27" in DOC
    assert "These are expectations, not results." in DOC and "**not tuned**" in DOC
    for limit in ("One run per card", "One GPU.", "A small model says little about large ones", "Time to a loss between cards is mostly step time"):
        assert limit in DOC
    row = next(line for line in (ROOT / "docs" / "ROADMAP.md").read_text().splitlines() if line.startswith("| B5 |"))
    assert "PLAN_TRAIN.md" in row and "results/raw_train/README.md" in row
    road = yaml.safe_load((ROOT / "configs" / "roadmap.yaml").read_text())
    assert next(s for s in road["stages"] if s["id"] == "train")["status"] == "planned"
    readme = (ROOT / "docs" / "REPORT.md").read_text()
    assert not (ROOT / "docs" / "train.html").exists()
    # the roadmap, the plan and the records page name the same jobs as the records hold, and no more
    from gpubench import train_report
    raw = ROOT / "results" / "raw_train"
    rep = train_report.report(raw, PLAN)
    assert rep == json.loads((raw / "report.json").read_text()) and (raw / "report.md").read_text() == train_report.markdown(rep)
    records = (raw / "README.md").read_text()
    if rep["jobs"] == ["a40", "a100", "h200", "a40-again"]:                            # part D is not in: nobody says it is
        assert "measured in three of four parts, one run per card" in row and "(part D) is submitted and has not run" in row
        assert "**Parts A, B and C are\nmeasured, one run per card and a second run on the A40" in DOC and "has not run" in DOC
        assert "**Parts A, B and C of the plan are measured" in records and "has not run; nothing below is about it" in records
        assert "is measured in three of its four parts, one run per card" in readme and "the run with 32-bit arithmetic has not run" in readme
        assert not (raw / "a40-32bit").exists() and "full_precision" in rep["not_measured"]
    assert f"{rep['inside']} of {rep['ranges']} ranges" in records and all(f"`{j}/`" in records for j in rep["jobs"])
    for miss in rep["misses"]:
        assert f"| {miss['what']} | {miss['card']} | {miss['low']:g} to {miss['high']:g} | {train_report.num(miss['value'])} | **outside** |" in records
    assert all(c["ok"] is not False for c in rep["checks"]) and all(r["status"] == "ok" and r["steps"] == PLAN["train"]["steps"] for r in rep["runs"].values())
    charges = json.loads((raw / "charges.json").read_text())["jobs"]
    assert {c["job"] for c in charges} == {"prepare", *rep["jobs"]}                    # every job that is here has its charge
    spent = sum(c["elapsed_s"] / 3600 * c["su_per_hour"] for c in charges)
    assert f"**{spent:.2f} SU** of at most {PLAN['ceiling_su']}" in records and spent < PLAN["report_at_su"]
    assert all(c["partition"] in PLAN["rates"] and PLAN["rates"][c["partition"]] == c["su_per_hour"] for c in charges)
    assert not list(raw.rglob("*.pt")) and not list(raw.rglob("*.bin")) and not list(raw.rglob("slurm-*"))
    for written in ("gpubench/train_text.py", "gpubench/train_run.py", "cluster/slurm/setup_train.sh", "cluster/slurm/job_train.sbatch"):
        assert (ROOT / written).exists() and f"`{written}`" in DOC                      # what the document says was written since
    assert "Nothing of that trial is a measurement." in DOC


# ---------- the order of the text, the learning rate, the levels ----------

def test_every_card_reads_the_same_pieces_and_none_twice():
    order = train.window_order(n_tokens=10_000 * 16 + 1, context=16, seed=0)
    assert sorted(order.tolist()) == list(range(10_000))                                # every piece once
    assert np.array_equal(order, train.window_order(10_000 * 16 + 1, 16, 0)) and not np.array_equal(order, train.window_order(10_000 * 16 + 1, 16, 1))
    assert len(train.window_order(10_000 * 16, 16, 0)) == 9_999                         # the last piece has no next token to predict
    read = np.concatenate([train.batch_windows(order, step, 64) for step in range(156)])
    assert len(set(read.tolist())) == len(read) == 156 * 64
    with pytest.raises(ValueError):
        train.batch_windows(order, 156, 64)                                             # 157 x 64 is more than 10,000


def test_the_learning_rate_of_a_step():
    t = PLAN["train"]
    top, warm, last = t["optimizer"]["lr"], t["schedule"]["warmup_steps"], t["steps"] - 1
    rates = [train.learning_rate(s, PLAN) for s in range(t["steps"])]
    assert rates[0] == pytest.approx(top / warm) and rates[warm - 1] == pytest.approx(top) and max(rates) == pytest.approx(top)
    assert rates[last] == pytest.approx(top * t["schedule"]["final_lr_ratio"])
    assert all(a < b for a, b in zip(rates[:warm - 1], rates[1:warm])) and all(a >= b for a, b in zip(rates[warm:], rates[warm + 1:]))


def test_the_first_evaluation_at_or_under_a_level():
    evaluations = [{"step": 250, "loss": 3.4}, {"step": 500, "loss": 2.6}, {"step": 750, "loss": 2.0}, {"step": 1000, "loss": 2.1}, {"step": 1250, "loss": 1.9}]
    assert train.first_reached(evaluations, 2.5)["step"] == 750 and train.first_reached(evaluations, 2.0)["step"] == 750
    assert train.first_reached(evaluations, 1.5) is None


# ---------- the model, at toy size ----------

torch = pytest.importorskip("torch")


def weights(model) -> int:
    return sum(p.numel() for p in model.parameters())


def test_the_count_of_weights_is_that_of_the_real_model():
    torch.manual_seed(0)
    assert weights(train.build_model(TOY)) == train.parameters(TOY)["all"]
    assert weights(train.build_model(PLAN)) == train.parameters(PLAN)["all"] == 29_676_544


def test_a_position_sees_only_what_came_before_it():
    torch.manual_seed(0)
    model = train.build_model(TOY).eval()
    a = torch.randint(0, 24, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 24                                                    # change the text from position 10 on
    with torch.no_grad():
        la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6) and not torch.allclose(la[0, 10:], lb[0, 10:], atol=1e-6)


def test_it_starts_knowing_nothing_and_learns_a_pattern():
    torch.manual_seed(0)
    model = train.build_model(TOY)
    text = torch.arange(17 * 8).reshape(8, 17) % 24                                     # 0, 1, 2, ... round and round
    tokens, targets = text[:, :-1], text[:, 1:]
    first = model(tokens, targets)[1].item()
    assert abs(first - math.log(24)) < 0.3                                              # ln(vocabulary)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(60):
        optimizer.zero_grad()
        loss = model(tokens, targets)[1]
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.3 < first
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 17, dtype=torch.long))                                     # longer than the context
