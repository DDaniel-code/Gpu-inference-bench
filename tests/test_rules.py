"""Every alert rule fires in the cases written for it, and only in those."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gpubench.stub_server import BUCKETS
from observability import rules

ROOT = Path(__file__).resolve().parent.parent
CONFIG = rules.load()
CASES = yaml.safe_load((ROOT / "observability" / "rules_test.yaml").read_text())


def expand(key: str, text: str) -> list:
    """One signal of a case, tick by tick (the notation is explained in rules_test.yaml)."""
    out: list = []
    if key == "procs":
        for states, n in re.findall(r"([A-Z]+) x(\d+)", text):
            out += [{str(100 + i): {"name": f"p{i}", "state": s, "cpu_s": 0.0} for i, s in enumerate(states)}] * int(n)
        return out
    cum, total, count = [0.0] * (len(BUCKETS) + 1), 0.0, 0
    for part in text.split():
        body, n = part.rsplit("x", 1)
        for _ in range(int(n)):
            if "*" in body:                                   # histogram: value*observations
                value, obs = (float(x) for x in body.split("*"))
                for i, bound in enumerate(BUCKETS + [float("inf")]):
                    if value <= bound:
                        cum[i] += obs
                total, count = total + value * obs, count + obs
                out.append({"le": BUCKETS + [float("inf")], "cum": list(cum), "sum": total, "count": count})
            elif "+" in body:                                 # counter: start+step, or +step to go on
                start, step = body.split("+")
                out.append(float(start) if start and _ == 0 else out[-1] + float(step))
            else:
                out.append(None if body == "_" else float(body))
    return out


def series(case: dict) -> list[dict]:
    columns = {key: expand(key, text) for key, text in case["series"].items()}
    length = {len(v) for v in columns.values()}
    assert len(length) == 1, f"signals of different length in case {case['case']!r}: { {k: len(v) for k, v in columns.items()} }"
    step = case.get("interval_s", 1)
    return [{"t": i * step, **{key: values[i] for key, values in columns.items()}} for i in range(length.pop())]


def test_notation():
    assert expand("up", "1x2 _x1 0x2") == [1.0, 1.0, None, 0.0, 0.0]
    assert expand("c", "0+50x3 +0x2 +5x2") == [0.0, 50.0, 100.0, 100.0, 100.0, 105.0, 110.0]
    h = expand("ttft", "0.2*5x2 5*1x1")
    assert [x["count"] for x in h] == [5, 10, 11] and h[-1]["cum"][BUCKETS.index(0.25)] == 10 and h[-1]["cum"][-1] == 11
    assert [sorted(p["state"] for p in tick.values()) for tick in expand("procs", "SR x1 DR x2")] == [["R", "S"], ["D", "R"], ["D", "R"]]


@pytest.mark.parametrize("case", CASES, ids=[f"{c['rule']}: {c['case']}" for c in CASES])
def test_rule_case(case):
    rule = next(r for r in CONFIG["rules"] if r["name"] == case["rule"])
    got = [{"fired_at": a.fired_at, "resolved_at": a.resolved_at} for a in rules.evaluate(series(case), [rule])]
    assert got == case["expect"]


def test_every_rule_has_a_case_that_fires_and_one_that_does_not():
    for rule in CONFIG["rules"]:
        mine = [c for c in CASES if c["rule"] == rule["name"]]
        assert any(c["expect"] for c in mine), f"{rule['name']}: no case in which it fires"
        assert any(not c["expect"] for c in mine), f"{rule['name']}: no case in which it stays quiet"
        assert rule["severity"] in ("page", "warn") and rule["summary"] and rule["first_look"]
    assert {c["rule"] for c in CASES} <= {r["name"] for r in CONFIG["rules"]}


def test_a_restarted_server_does_not_look_like_negative_progress():
    rows = [{"t": t, "running": 1, "generation_tokens_total": v} for t, v in enumerate([100, 200, 300, 0, 40, 90, 150, 220, 300])]
    assert rules.reduced(rows, 4, "generation_tokens_total", "increase", 3) == 100 + 0 + 40   # 200, 300, restart, 40
    assert rules.reduced(rows, 8, "generation_tokens_total", "rate", 4) == pytest.approx((300 - 40) / 4)
    assert rules.evaluate(rows, [r for r in CONFIG["rules"] if r["name"] == "TokensStopped"]) == []


def test_callers_view_is_merged_by_time():
    rows = [{"t": 1000.0 + i} for i in range(6)]
    records = [{"t_start": 0.2, "e2e_s": 0.5, "ok": True}, {"t_start": 1.0, "e2e_s": 1.5, "ok": False},
               {"t_start": 2.9, "e2e_s": None, "ok": False}, {"t_start": 3.0, "e2e_s": 9.0, "ok": True}]
    merged = rules.merge_requests(rows, records, t_origin=1000.0)
    assert [(r["client_done"], r["client_errors"]) for r in merged] == [(0, 0), (1, 0), (1, 0), (3, 2), (3, 2), (3, 2)]


def test_objectives_are_judged_only_where_they_can_be():
    rows = series({"case": "", "series": {"up": "1x90 0x10", "ttft": "0.2*5x50 0.2*0x50",
                                          "client_done": "0+10x100", "client_errors": "0+0x100"}})
    report = {r["name"]: r for r in rules.slo_report(rows, CONFIG["slos"])}
    assert report["availability"]["good_share"] == 0.9 and report["availability"]["met"] is False
    # first-token latency is judged only while requests are being answered: afterwards there is nothing to measure
    assert report["first-token-latency"]["met"] is True and report["first-token-latency"]["ticks_judged"] < 90
    assert report["errors"]["good_share"] == 1.0 and report["errors"]["met"] is True


def test_command_line_on_a_recorded_series(tmp_path):
    rows = series({"case": "", "series": {"up": "1x5 0x10 1x5", "gpu_mem_mib": "15000x20"}})
    (tmp_path / "series.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = subprocess.run([sys.executable, "-m", "observability.rules", str(tmp_path / "series.jsonl")],
                          cwd=ROOT, capture_output=True, text=True)
    out = json.loads(done.stdout)
    assert done.returncode == 1                                   # a page-level alert fired
    assert [(a["rule"], a["fired_at"], a["resolved_at"]) for a in out["alerts"]] == [("ServerDown", 8, 15)]
    assert next(s for s in out["slos"] if s["name"] == "availability")["good_share"] == 0.5


# ---------- the rule against what was really recorded ----------

RAW = ROOT / "results" / "raw"


@pytest.fixture(scope="module")
def replayed() -> dict:
    from gpubench import stalls
    from observability import replay

    return {(s["gpu"], s["stage"], s["set_aside"]): (s, replay.judge(s["dir"], RAW / s["gpu"])[1]) for s in stalls.scan(RAW)}


def test_the_recorded_stall_would_have_paged_within_two_seconds(replayed):
    """incidents/2026-12-04-server-stalls.md: twelve stalls, noticed by a person after the job had ended."""
    stage, alerts = replayed[("h200", "hermes3-llama3.1-8b__vllm", True)]
    spans = sorted((s["start"], s["seconds"]) for r in stage["rows"] for s in r["spans"])
    assert len(alerts) == len(spans) == 12 and {a.rule for a in alerts} == {"GpuIdleWithWork"}
    for alert, (start, seconds) in zip(alerts, spans):
        assert alert.pending_at == pytest.approx(start, abs=0.01)
        assert alert.fired_at - alert.pending_at == pytest.approx(2.0, abs=0.01)          # the rule's `for`
        assert alert.resolved_at - alert.pending_at == pytest.approx(seconds, abs=0.01)


def test_the_live_rule_and_the_check_on_finished_records_agree_everywhere(replayed):
    assert len(replayed) == 26
    for (gpu, stage, _), (view, alerts) in replayed.items():
        assert len(alerts) == view["spans"], f"{gpu}/{stage}"
    quiet = [key for key, (_, alerts) in replayed.items() if not alerts]
    assert all((gpu, stage, False) in quiet for gpu in ("l4", "a10g", "l40s") for stage in
               ("qwen2.5-7b__vllm", "qwen2.5-7b__hf", "hermes3-llama3.1-8b__vllm", "granite3.3-8b__vllm"))
    assert ("h200", "hermes3-llama3.1-8b__vllm", False) in quiet                          # the second measurement


# ---------- only the documented subset is accepted ----------

@pytest.mark.parametrize("change, message", [
    ({"reduce": "predict_linear", "window_s": 60}, "unsupported reduction"),
    ({"op": "=~"}, "unsupported comparison"),
    ({"by": "model_name"}, "unsupported key"),
    ({"reduce": "avg"}, "needs window_s"),
    ({"value": "up"}, "must be a number"),
])
def test_a_rule_outside_the_supported_subset_is_refused(tmp_path, change, message):
    config = {"slos": [], "rules": [{"name": "X", "severity": "page", "all": [{"signal": "up", "op": "==", "value": 0, **change}]}]}
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=message):
        rules.load(path)


def test_rule_level_keys_are_checked_too(tmp_path):
    for extra, message in (({"or": []}, "unsupported key"), ({"severity": "critical"}, "page or warn")):
        rule = {"name": "X", "severity": "page", "all": [{"signal": "up", "op": "==", "value": 0}], **extra}
        path = tmp_path / "rules.yaml"
        path.write_text(yaml.safe_dump({"rules": [rule]}))
        with pytest.raises(ValueError, match=message):
            rules.load(path)


def test_the_readme_lists_exactly_the_supported_reductions():
    text = (ROOT / "observability" / "README.md").read_text()
    section = text[text.index("## What the rule evaluator supports"):text.index("## Limits")]
    for name in rules.REDUCTIONS:
        if name != "last":
            assert f"`{name}`" in section or f"reduce: {name}" in section, name
    for op in rules.OPS:
        assert f"`{op}`" in section
    used = {c.get("reduce", "last") for r in rules.load()["rules"] for c in r["all"]}
    assert used <= set(rules.REDUCTIONS)
