"""capacity/: a run keeps the promise or does not, and the plan uses only rates that kept it."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from capacity import plan, sweep

ROOT = Path(__file__).resolve().parent.parent
PROMISE = {"first_token_s": 2.0, "answer_s": 10.0, "share": 0.95, "unanswered": 0.01}


def records(n: int = 300, duration: float = 30.0, first: float = 0.2, answer=4.0, late_first: int = 0, lost: int = 0,
            only_at_end: bool = False) -> list[dict]:
    """n requests due evenly over the run. `late_first` of them get a first token after 5 s and `lost`
    get no answer: spread over the run, or all at its end. `answer` may be a function of the due time."""
    out = []
    bad = set(range(n - late_first - lost, n)) if only_at_end else set(range(0, n, max(1, n // max(1, late_first + lost)))[:late_first + lost])
    for i in range(n):
        t = duration * i / n
        r = {"t_due": t, "ok": True, "ttft_from_due_s": first, "e2e_from_due_s": answer(t) if callable(answer) else answer}
        if i in bad:
            if len([x for x in bad if x <= i]) <= lost:
                r.update(ok=False, ttft_from_due_s=None, e2e_from_due_s=None)
            else:
                r["ttft_from_due_s"] = 5.0
        out.append(r)
    return out


def test_the_promise_file():
    p = plan.load_promise()
    assert p == PROMISE
    rules = yaml.safe_load((ROOT / "observability" / "rules.yaml").read_text())
    slo = next(s for s in rules["slos"] if s["name"] == "first-token-latency")
    assert p["first_token_s"] == slo["good"]["value"]            # one number for the first token in both places


def test_a_bad_promise_is_refused(tmp_path):
    for change in ({"share": 1.2}, {"answer_s": 0}, {"unanswered": "few"}):
        f = tmp_path / "p.yaml"
        f.write_text(yaml.safe_dump({"promise": PROMISE | change}))
        with pytest.raises(ValueError):
            plan.load_promise(f)


def test_a_run_that_is_in_time_keeps_the_promise():
    v = plan.judge(records(), 30.0, PROMISE)
    assert v["kept"] and v["why"] == [] and v["rate"] == 10.0
    assert v["whole"] == {"requests": 300, "unanswered": 0.0, "first_token": 1.0, "answer": 1.0} and v["end_over_start"] == 1.0


def test_late_first_tokens_break_it_only_beyond_the_share():
    assert plan.judge(records(late_first=15), 30.0, PROMISE)["kept"]                      # 5 % late: still 95 % in time
    v = plan.judge(records(late_first=21), 30.0, PROMISE)
    assert not v["kept"] and "first_token (whole run)" in v["why"] and not any("answer" in w for w in v["why"])


def test_a_request_without_an_answer_counts_as_unanswered_and_as_late():
    assert plan.judge(records(lost=3), 30.0, PROMISE)["kept"]                             # 1 %
    v = plan.judge(records(lost=6), 30.0, PROMISE)                                        # 2 %: too many, though 98 % were in time
    assert v["why"] == ["unanswered (whole run)", "unanswered (last third)"] and v["whole"]["first_token"] == 0.98
    v = plan.judge(records(lost=30), 30.0, PROMISE)
    assert {"unanswered (whole run)", "first_token (whole run)", "answer (whole run)"} <= set(v["why"])


def test_a_run_whose_end_is_bad_does_not_keep_it():
    """12 late requests of 300 are within the share; all of them in the last third are not."""
    assert plan.judge(records(late_first=12), 30.0, PROMISE)["kept"]
    v = plan.judge(records(late_first=12, only_at_end=True), 30.0, PROMISE)
    assert v["why"] == ["first_token (last third)"] and v["whole"]["first_token"] == 0.96 and v["last_third"]["first_token"] == 0.88


def test_a_server_that_falls_behind_does_not_keep_it_even_inside_the_times():
    """Every answer within 10 s, but each takes longer than the one before: the run ended before the promise broke."""
    v = plan.judge(records(answer=lambda t: 1.0 + 0.2 * t), 30.0, PROMISE)
    assert v["whole"]["answer"] == 1.0 and v["why"] == ["falling behind"] and v["end_over_start"] > 3
    assert plan.judge(records(answer=lambda t: 4.0 + 0.02 * t), 30.0, PROMISE)["kept"]    # 12 % slower at the end is not falling behind


def test_closed_loop_records_are_refused():
    with pytest.raises(ValueError, match="open-loop"):
        plan.judge([{"ok": True, "ttft_s": 0.1, "e2e_s": 1.0}], 30.0, PROMISE)


def run_at(rate: float, kept: bool, **shape) -> dict:
    return {"rate": rate, "kept": kept, "model": "m", "prompt": "short", "output_tokens": 128} | shape


def test_the_kept_rate_needs_every_lower_rate_to_keep_the_promise():
    b = plan.bracket([run_at(8, True), run_at(4, True), run_at(12, False), run_at(16, False)])
    assert b == {"kept_rate": 8, "broke_rate": 12, "kept_above_broken": []}
    b = plan.bracket([run_at(4, True), run_at(8, False), run_at(12, True)])
    assert b == {"kept_rate": 4, "broke_rate": 8, "kept_above_broken": [12]}             # 12 is not used
    assert plan.bracket([run_at(4, False), run_at(8, False)])["kept_rate"] is None
    assert plan.bracket([run_at(4, True), run_at(8, True)]) == {"kept_rate": 8, "broke_rate": None, "kept_above_broken": []}
    with pytest.raises(ValueError, match="different request shapes"):
        plan.bracket([run_at(4, True), run_at(8, True, prompt="long")])


def test_cards():
    assert plan.cards(40, 8.0, spare=1) == {"demand": 40, "to_keep_the_promise": 5, "spare": 1, "cards": 6, "share_of_kept_rate_used": 1.0}
    assert plan.cards(41, 8.0, spare=0)["cards"] == 6 and plan.cards(0.5, 8.0, spare=0)["cards"] == 1
    assert plan.cards(2.4, 0.8, spare=0)["to_keep_the_promise"] == 3                      # 2.4 / 0.8 is 3, not 4 after rounding in floats
    assert plan.cards(40, None) is None                                                   # nothing kept the promise: no plan
    for bad in ((0, 8.0, 1), (40, 8.0, -1)):
        with pytest.raises(ValueError):
            plan.cards(*bad)


def test_peak_rate_is_the_table_s_largest_output_rate():
    cells = pd.read_csv(ROOT / "results" / "summary" / "cells.csv")
    peak = plan.peak_rate(cells, "a40", "qwen2.5-7b", "short")
    d = cells[(cells.gpu == "a40") & (cells.model == "qwen2.5-7b") & (cells.prompt == "short") & (cells.engine == "vllm")]
    assert peak["output_tok_s"] == pytest.approx(d.agg_tok_s_mean.max(), abs=0.05) and peak["rate"] == pytest.approx(d.agg_tok_s_mean.max() / 128, abs=0.01)
    assert plan.peak_rate(cells, "a40", "no-such-model", "short") is None


def test_the_two_rates_of_the_real_run_give_no_limit():
    """results/capacity/a40-two-rates/: the loads of the reliability session, judged. Both kept the promise, so the limit is not known."""
    loads = [ROOT / "results" / "reliability" / "a40" / "session" / f"load-{i}" for i in (1, 2)]
    rep = plan.report(loads, plan.load_promise(), demand=40)
    assert [r["kept"] for r in rep["runs"]] == [True, True] and rep["broke_rate"] is None
    assert rep["kept_rate"] == pytest.approx(7.93, abs=0.01) and rep["plan"]["to_keep_the_promise"] == 6
    assert all(0.9 < r["end_over_start"] < 1.1 for r in rep["runs"])                      # a server that keeps up: as fast at the end as at the start
    assert "the limit is not known" in plan.markdown(rep)
    published = ROOT / "results" / "capacity" / "a40-two-rates"
    assert json.loads((published / "report.json").read_text()) == json.loads(json.dumps(rep))
    assert (published / "report.md").read_text() == plan.markdown(rep)


def test_the_published_stub_sweep_is_what_its_runs_give():
    out = ROOT / "results" / "capacity" / "stub"
    settings = json.loads((out / "sweep.json").read_text())
    paths = [out / name for name in settings["rates_run"]]
    rep = plan.report(paths, settings["promise"])
    assert json.loads((out / "report.json").read_text()) == json.loads(json.dumps(rep))
    assert (out / "report.md").read_text() == plan.markdown(rep)
    # the stub's limit is known (sweep.STUB_ARGS): 4 at a time, 0.2 s each. The bracket must contain it.
    limit = 4 / (0.04 + settings["output_tokens"] * 0.01)
    assert rep["kept_rate"] < limit < rep["broke_rate"] and not rep["kept_above_broken"]
    assert settings["ended"] == "2 rates in a row broke the promise" and len(paths) < len(settings["rates_asked"])


@pytest.mark.parametrize("card", ["a40", "a100"])
def test_the_published_sweep_of_a_card_is_what_its_runs_give(card):
    out = ROOT / "results" / "capacity" / card
    settings = json.loads((out / "sweep.json").read_text())
    assert settings["engine"] == "vllm" and settings["promise"] == plan.load_promise()
    rep = plan.report([out / name for name in settings["rates_run"]], settings["promise"])
    assert json.loads((out / "report.json").read_text()) == json.loads(json.dumps(rep))
    assert (out / "report.md").read_text() == plan.markdown(rep)
    assert [r["kept"] for r in rep["runs"]] == [True, True, True, False, False]
    # the load generator was not what broke the promise: up to the broke rate no request waited on its side
    for r in rep["runs"]:
        summary = json.loads((out / r["run"] / "summary.json").read_text())
        if r["rate"] <= rep["broke_rate"]:
            assert summary["backlog_peak"] == 0 and summary["send_delay_s"]["max"] < 0.05
    # the texts name the two rates of the report
    for f in ("docs/REPORT.md", "docs/ROADMAP.md", "capacity/README.md", "results/capacity/README.md"):
        text = (ROOT / f).read_text()
        assert all(f"{rate:.2f}" in text for rate in (rep["kept_rate"], rep["broke_rate"])), f


def test_the_table_of_cards_is_the_plan_of_the_two_sweeps():
    text = (ROOT / "capacity" / "README.md").read_text()
    kept = {c: json.loads((ROOT / "results" / "capacity" / c / "report.json").read_text())["kept_rate"] for c in ("a40", "a100")}
    for demand in (10, 40, 100):
        a40, a100 = (plan.cards(demand, kept[c])["to_keep_the_promise"] for c in ("a40", "a100"))
        assert f"| {demand} | {a40} + 1 | {a100} + 1 |" in text
    assert f"{kept['a100'] / kept['a40']:.1f} times the load" in text
    # the two sweeps can be compared: same promise and same request
    s40, s100 = (json.loads((ROOT / "results" / "capacity" / c / "sweep.json").read_text()) for c in ("a40", "a100"))
    assert all(s40[k] == s100[k] for k in ("promise", "model", "prompt", "output_tokens", "seconds", "request_timeout_s", "engine"))


def test_a_sweep_against_the_stub(tmp_path):
    """Limit of the stub: 20 requests a second. 6 is kept; 32 and 40 are not, and after one broken rate the sweep stops."""
    rep = sweep.run(tmp_path, [6, 32, 40], 5.0, PROMISE, stop_after=1, pause_s=0.2, max_in_flight=500)
    assert [r["kept"] for r in rep["runs"]] == [True, False] and rep["kept_rate"] < 20 < rep["broke_rate"]
    assert "falling behind" in rep["runs"][1]["why"]
    settings = json.loads((tmp_path / "sweep.json").read_text())
    assert settings["rates_run"] == ["rate-6", "rate-32"] and settings["ended"] == "1 rates in a row broke the promise"
    assert settings["max_in_flight"] == json.loads((tmp_path / "rate-32" / "summary.json").read_text())["limits"]["max_in_flight"] == 500
    assert not (tmp_path / "rate-40").exists() and (tmp_path / "report.md").read_text() == plan.markdown(rep)
    with pytest.raises(ValueError, match="rising"):
        sweep.run(tmp_path / "x", [8, 4], 5.0, PROMISE)


def test_the_cluster_job_runs_one_sweep_on_a_real_server():
    code = (ROOT / "cluster" / "slurm" / "job_capacity.sbatch").read_text()
    call = code[code.index("-m capacity.sweep"):]
    for part in ("--engine vllm", '--rates "$RATES"', "--plan configs/plan_full.yaml", "--output-tokens 128", "--stop-after 2",
                 '--start-timeout "$START_TIMEOUT"', "--max-in-flight 2048"):
        assert part in call
    # a start has taken more than 900 s on a shared file system; the server gets twice that
    assert int(re.search(r"START_TIMEOUT=\$\{START_TIMEOUT:-(\d+)\}", code).group(1)) >= 1800
    # the documented way to submit does not put the comma list into --export, where it would be cut at the first comma
    for text in (code, (ROOT / "cluster" / "slurm" / "README.md").read_text()):
        assert "RATES=4,8" in text and not any("--export=" in line and "RATES=" in line for line in text.splitlines())
    assert "#SBATCH --gpus=1" in code and "--account" not in code.split("set -uo pipefail")[1]     # account and partition come from the command line
