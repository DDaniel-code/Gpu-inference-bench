"""The Prometheus rule file and the promtool tests are generated from rules.yaml and its cases, and
the release of Prometheus is refused unless its checksum is right. promtool itself is not run here."""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from observability import cases, fetch_prometheus as fetch, promtool_check, rules, to_prometheus as prom

ROOT = Path(__file__).resolve().parent.parent
CONFIG = rules.load()
CASES = cases.load()


def test_durations_and_numbers():
    assert [prom.duration(s) for s in (1, 0.5, 6, 61, 7.5)] == ["1s", "500ms", "6s", "61s", "7500ms"]
    assert [prom.number(v) for v in (1.0, 0.95, 15300.0, 0.05)] == ["1", "0.95", "15300", "0.05"]
    with pytest.raises(ValueError):
        prom.duration(0.0004)


def test_conditions_as_promql():
    e = prom.expression
    assert e({"signal": "up", "op": "==", "value": 0}) == "gpubench_up == 0"
    # a window of W seconds is the range W + one scrape interval: a range is open on its older side
    assert e({"signal": "write_probe_s", "reduce": "max", "window_s": 5, "op": ">=", "value": 1.0}) == "max_over_time(gpubench_write_probe_s[6s]) >= 1"
    assert e({"signal": "x", "reduce": "rate", "window_s": 5, "op": ">", "value": 2}, scrape_s=0.5) == "rate(gpubench_x[5500ms]) > 2"
    assert e({"signal": "ttft", "reduce": "p95", "window_s": 60, "op": ">", "value": 2.0}) == "histogram_quantile(0.95, rate(gpubench_ttft_bucket[61s])) > 2"
    # a ratio never divides by zero
    assert e({"signal": "a", "over": "b", "reduce": "increase", "window_s": 30, "op": ">", "value": 0.05}) == \
        "increase(gpubench_a[31s]) / (increase(gpubench_b[31s]) > 0) > 0.05"
    with pytest.raises(ValueError, match="missing"):
        e({"signal": "up", "op": "==", "value": 0, "missing": True})


def test_every_rule_is_translated_with_its_for_and_severity():
    group = prom.rule_file(CONFIG)["groups"][0]
    assert [a["alert"] for a in group["rules"]] == [r["name"] for r in CONFIG["rules"]]
    for a, r in zip(group["rules"], CONFIG["rules"]):
        assert a["labels"] == {"severity": r["severity"]} and a["annotations"]["summary"] == r["summary"]
        assert a.get("for") == (prom.duration(r["for_s"]) if r.get("for_s") else None)
        assert a["expr"].count(" and ") == len(r["all"]) - 1
        for cond in r["all"]:
            assert "gpubench_" + cond["signal"] in a["expr"]


def test_the_rule_file_in_the_repository_is_current():
    assert prom.RULE_FILE.read_text() == prom.rule_file_text(CONFIG)
    assert yaml.safe_load(prom.RULE_FILE.read_text()) == prom.rule_file(CONFIG)
    done = subprocess.run([sys.executable, "-m", "observability.to_prometheus", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_values_are_written_out_and_failed_readings_are_stale():
    assert prom.values([1.0, 1.0, None, 0.5]) == "1 1 stale 0.5"
    rows = cases.series({"case": "", "series": {"running": "1x2 _x1", "waiting": "2x3", "ttft": "0.2*5x3", "procs": "SR x2 DR x1"}})
    got = {s["series"]: s["values"] for s in prom.input_series(rows)}
    assert got["gpubench_running"] == "1 1 stale" and got["gpubench_in_flight"] == "3 3 stale"      # derived, as rules.py derives it
    assert got["gpubench_procs_blocked"] == "0 0 1" and "gpubench_procs" not in got
    assert got['gpubench_ttft_bucket{le="0.1"}'] == "0 0 0" and got['gpubench_ttft_bucket{le="0.25"}'] == "5 10 15"
    assert got['gpubench_ttft_bucket{le="+Inf"}'] == "5 10 15" and len([k for k in got if "_bucket" in k]) == len(cases.BUCKETS) + 1
    assert not any(re.search(r"\dx\d", v) for v in got.values())                                 # never promtool's short form


def test_the_promtool_tests_say_what_rules_py_says_at_every_tick():
    files = prom.test_files(CASES, CONFIG)
    assert sorted(files) == ["alerts_test_1s.yml", "alerts_test_500ms.yml"]
    tests = [(name, t) for name, f in files.items() for t in f["tests"]]
    assert len(tests) == len(CASES)
    for name, f in files.items():
        assert f["rule_files"] == ["alerts.yml"] and all(t["interval"] == f["evaluation_interval"] for t in f["tests"])
    by_name = {f"{c['rule']}: {c['case']}": c for c in CASES}
    for _, t in tests:
        case = by_name[t["name"]]
        step = case.get("interval_s", 1)
        firing_at = [i * step for i, check in enumerate(t["alert_rule_test"]) if check["exp_alerts"]]
        expected = []
        for a in case["expect"]:                              # the ticks from fired_at up to, not including, resolved_at
            end = a["resolved_at"] if a["resolved_at"] is not None else len(t["alert_rule_test"]) * step
            expected += [i * step for i in range(len(t["alert_rule_test"])) if a["fired_at"] <= i * step < end]
        assert firing_at == expected, t["name"]
        assert all(check["alertname"] == case["rule"] for check in t["alert_rule_test"])
        assert all(len(s["values"].split()) == len(t["alert_rule_test"]) for s in t["input_series"])


def test_command_writes_rule_file_and_tests(tmp_path):
    done = subprocess.run([sys.executable, "-m", "observability.to_prometheus", "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["alerts.yml", "alerts_test_1s.yml", "alerts_test_500ms.yml"]
    one = yaml.safe_load((tmp_path / "alerts_test_500ms.yml").read_text())
    assert one["tests"][0]["alert_rule_test"][1]["eval_time"] == "500ms"


# ---------- the controls and the runner ----------

def test_controls_are_wrong_in_the_one_way_they_say(tmp_path):
    right = prom.write(tmp_path / "right", CONFIG, CASES)
    assert right == ["alerts_test_1s.yml", "alerts_test_500ms.yml"]
    read = lambda d, name: (tmp_path / d / name).read_text()
    for name in prom.CONTROLS:
        prom.write(tmp_path / name, CONFIG, CASES, control=name)
    # narrow-range: only the ranges differ
    assert "[5s]" in read("narrow-range", "alerts.yml") and "[6s]" not in read("narrow-range", "alerts.yml")
    assert yaml.safe_load(read("narrow-range", "alerts.yml")) != prom.rule_file(CONFIG)
    assert read("narrow-range", "alerts_test_1s.yml") == read("right", "alerts_test_1s.yml")
    # missing-not-stale: only the failed readings differ
    assert yaml.safe_load(read("missing-not-stale", "alerts.yml")) == prom.rule_file(CONFIG)
    assert "stale" not in read("missing-not-stale", "alerts_test_1s.yml")
    assert read("missing-not-stale", "alerts_test_1s.yml").replace(" _", " stale") == read("right", "alerts_test_1s.yml")
    # wrong-expectation: one check differs
    a, b = yaml.safe_load(read("wrong-expectation", "alerts_test_1s.yml")), yaml.safe_load(read("right", "alerts_test_1s.yml"))
    differ = [(x, y) for ta, tb in zip(a["tests"], b["tests"]) for x, y in zip(ta["alert_rule_test"], tb["alert_rule_test"]) if x != y]
    assert len(differ) == 1 and differ[0][0]["exp_alerts"] and not differ[0][1]["exp_alerts"]
    # every case a control names exists
    names = {f"{c['rule']}: {c['case']}" for c in CASES}
    assert all(set(c["must_fail"] or []) <= names for c in prom.CONTROLS.values())


PROMTOOL_OUTPUT = """  FAILED:
    name: TokensStopped: running requests and no token from second 10 to 21,
    alertname: TokensStopped, time: 13s, 
        exp:[], 
        got:[
            0:
              Labels:{alertname="TokensStopped", severity="page"}
            ]

    name: StorageSlow: one write of 1.5 seconds,
    alertname: StorageSlow, time: 15s, 
        exp:[
            0:
              Labels:{alertname="StorageSlow", severity="warn"}
            ], 
        got:[]

    name: StorageSlow: one write of 1.5 seconds,
    alertname: StorageSlow, time: 16s, 
        exp:[], 
        got:[]
"""


def test_promtool_failures_are_read_from_its_output():
    got = promtool_check.failures(PROMTOOL_OUTPUT)
    assert [(f["name"], f["alert"], f["time"]) for f in got] == [
        ("TokensStopped: running requests and no token from second 10 to 21", "TokensStopped", "13s"),
        ("StorageSlow: one write of 1.5 seconds", "StorageSlow", "15s"), ("StorageSlow: one write of 1.5 seconds", "StorageSlow", "16s")]
    assert promtool_check.spans(got) == [("TokensStopped: running requests and no token from second 10 to 21", "at 13s"),
                                         ("StorageSlow: one write of 1.5 seconds", "at 2 ticks, 15s to 16s")]
    assert promtool_check.failures("  SUCCESS\n") == []


def fake_promtool(tmp_path: Path, body: str) -> str:
    """A stand-in for promtool: a script that answers by the directory it is run in."""
    script = tmp_path / "promtool"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


AGREES = """case "$1" in --version) echo "promtool, version 0.0.0 (fake)"; exit 0;; check) echo SUCCESS; exit 0;; esac
case "$(basename "$PWD")" in
  main) echo "  SUCCESS"; exit 0;;
  narrow-range) printf '  FAILED:\n    name: TokensStopped: running requests and no token from second 10 to 21,\n    alertname: TokensStopped, time: 13s, \n    name: StorageSlow: one write of 1.5 seconds,\n    alertname: StorageSlow, time: 15s, \n'; exit 1;;
  missing-not-stale) printf '  FAILED:\n    name: GpuHot: hot for twenty seconds and then the GPU cannot be read,\n    alertname: GpuHot, time: 35s, \n'; exit 1;;
  wrong-expectation) printf '  FAILED:\n    name: ServerDown: no answer for ten seconds,\n    alertname: ServerDown, time: 0s, \n'; exit 1;;
esac
"""


def test_the_runner_passes_only_if_the_tests_pass_and_every_control_is_rejected_where_expected(tmp_path):
    good = promtool_check.check(fake_promtool(tmp_path, AGREES), tmp_path / "work")
    assert good["ok"] and good["tests_ok"] and all(c["as_expected"] for c in good["controls"]) and good["cases"] == len(CASES)
    text = promtool_check.report(good, "2026-01-01 (UTC)")
    assert "**NO**" not in text and "version 0.0.0 (fake)" in text and "StorageSlow: one write of 1.5 seconds (at 15s)" in text

    accepts_all = 'case "$1" in --version) echo fake;; esac; echo SUCCESS; exit 0\n'      # a promtool that rejects nothing
    lazy = promtool_check.check(fake_promtool(tmp_path, accepts_all), tmp_path / "work2")
    assert lazy["tests_ok"] and not lazy["ok"] and not any(c["rejected"] for c in lazy["controls"])
    assert "**NO**" in promtool_check.report(lazy, "2026-01-01 (UTC)")

    elsewhere = AGREES.replace("StorageSlow: one write of 1.5 seconds,", "StorageSlow: writes of 0.3 seconds,")
    off = promtool_check.check(fake_promtool(tmp_path, elsewhere), tmp_path / "work3")
    assert not off["ok"] and [c["as_expected"] for c in off["controls"]] == [False, True, True]


def test_the_recorded_promtool_result_matches_the_rules_in_the_repository():
    text = promtool_check.RESULT.read_text()
    assert f"({len(CONFIG['rules'])} rules): yes" in text and f"in all {len(CASES)} cases" in text and "**NO**" not in text
    assert f"version {fetch.VERSION} " in text
    for name in prom.CONTROLS:
        assert f"| `{name}` |" in text


# ---------- the download ----------

def archive(path: Path, name: str, entries: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for member, data in entries.items():
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_pinned_release_is_the_official_one():
    assert fetch.RELEASE == f"https://github.com/prometheus/prometheus/releases/download/v{fetch.VERSION}"
    assert fetch.ARCHIVE == f"prometheus-{fetch.VERSION}.linux-amd64.tar.gz" and re.fullmatch(r"[0-9a-f]{64}", fetch.SHA256)
    with pytest.raises(ValueError, match="official"):
        fetch.download("https://example.org/prometheus.tar.gz", Path("unused"))


def test_listed_sum():
    text = "aa11  other.tar.gz\nBB22  prometheus-1.linux-amd64.tar.gz\n"
    assert fetch.listed_sum(text, "prometheus-1.linux-amd64.tar.gz") == "bb22" and fetch.listed_sum(text, "missing.tar.gz") is None


def test_a_right_archive_is_unpacked_and_recorded(tmp_path):
    a = archive(tmp_path / "p-1.tar.gz", "p-1", {"p-1/prometheus": b"binary", "p-1/promtool": b"tool"})
    digest = fetch.sha256_of(a)
    record = fetch.install(a, f"{digest}  p-1.tar.gz\n", tmp_path / "dest", name="p-1", pinned=digest)
    assert (tmp_path / "dest" / "p-1" / "promtool").read_bytes() == b"tool"
    assert record["sha256"] == digest and record["bytes"] == a.stat().st_size
    assert digest in (tmp_path / "dest" / "p-1" / fetch.RECORD).read_text()


@pytest.mark.parametrize("which", ["listed", "pinned", "not listed"])
def test_a_wrong_checksum_deletes_the_download_and_unpacks_nothing(tmp_path, which):
    a = archive(tmp_path / "p-1.tar.gz", "p-1", {"p-1/prometheus": b"binary"})
    digest, other = fetch.sha256_of(a), "0" * 64
    sums = {"listed": f"{other}  p-1.tar.gz\n", "pinned": f"{digest}  p-1.tar.gz\n", "not listed": f"{digest}  q.tar.gz\n"}[which]
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch.install(a, sums, tmp_path / "dest", name="p-1", pinned=other if which == "pinned" else digest)
    assert not a.exists() and not (tmp_path / "dest").exists()


def test_an_archive_that_writes_outside_its_directory_is_refused(tmp_path):
    a = archive(tmp_path / "p-1.tar.gz", "p-1", {"p-1/prometheus": b"binary", "../escape": b"x"})
    digest = fetch.sha256_of(a)
    with pytest.raises(ValueError, match="unexpected entry"):
        fetch.install(a, f"{digest}  p-1.tar.gz\n", tmp_path / "dest", name="p-1", pinned=digest)
    assert not (tmp_path / "escape").exists() and not (tmp_path / "dest" / "p-1").exists()
