"""The collector records what the stub server did, and keeps recording when the server does not answer."""
import asyncio
import math
import os
import threading
import time
from pathlib import Path

import pytest

from gpubench import arrivals, openloop
from gpubench.client import run_open_loop
from observability import promtext
from observability.collector import Collector, load_map, process_tree, read_series, read_stat, server_signals

ROOT = Path(__file__).resolve().parent.parent

TEXT = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 40.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 2.0
note{text="a \\"quoted\\" value, with a comma"} 1 1700000000000
# TYPE lat histogram
lat_bucket{le="0.1",model_name="m"} 2
lat_bucket{le="0.5",model_name="m"} 6
lat_bucket{le="1.0",model_name="m"} 10
lat_bucket{le="+Inf",model_name="m"} 12
lat_sum{model_name="m"} 9.5
lat_count{model_name="m"} 12
"""


# ---------- the text format ----------

def test_parse_values_labels_and_sums():
    samples = promtext.parse(TEXT)
    assert promtext.total(samples, "vllm:num_requests_running") == 3.0
    assert promtext.total(samples, "vllm:request_success") == 42.0                 # with or without _total, all label sets
    assert promtext.total(samples, "vllm:request_success", finished_reason="length") == 2.0
    assert promtext.total(samples, "missing") is None
    note = next(s for s in samples if s.name == "note")
    assert note.label("text") == 'a "quoted" value, with a comma' and note.value == 1.0     # the timestamp is dropped
    with pytest.raises(ValueError):
        promtext.parse("this is not a metric line at all }")


def test_histogram_and_quantiles():
    h = promtext.histogram(promtext.parse(TEXT), "lat")
    assert h == {"le": [0.1, 0.5, 1.0, math.inf], "cum": [2.0, 6.0, 10.0, 12.0], "sum": 9.5, "count": 12.0}
    assert promtext.quantile(0.5, h["le"], h["cum"]) == pytest.approx(0.5)         # rank 6 is the top of the second bucket
    assert promtext.quantile(0.25, h["le"], h["cum"]) == pytest.approx(0.1 + 0.4 * (3 - 2) / 4)
    assert promtext.quantile(0.1, h["le"], h["cum"]) == pytest.approx(0.1 * 1.2 / 2)
    assert promtext.quantile(0.95, h["le"], h["cum"]) == 1.0                       # in the +Inf bucket: the last finite bound
    assert promtext.quantile(0.5, h["le"], [0, 0, 0, 0]) is None
    # between two scrapes only the difference counts
    later = [2.0, 6.0, 30.0, 32.0]
    delta = [b - a for a, b in zip(h["cum"], later)]
    assert 0.5 < promtext.quantile(0.5, h["le"], delta) <= 1.0
    assert promtext.histogram(promtext.parse(TEXT), "absent") is None


def test_every_mapped_signal_is_served_by_the_stub(stub):
    import urllib.request

    url = stub()
    signals = server_signals(urllib.request.urlopen(f"{url}/metrics").read().decode(), load_map())
    assert all(v is not None for v in signals.values()), signals
    assert signals["running"] == 0 and signals["ttft"]["count"] == 0 and math.isinf(signals["ttft"]["le"][-1])


# ---------- the collector ----------

def test_series_follows_the_load(stub, tmp_path):
    # two at a time, 0.3 s each; twelve requests arrive within 0.6 s, so most of them wait
    url = stub("--ttft-base=0.2", "--token-interval=0.01", "--max-concurrent=2")
    collector = Collector(url, tmp_path / "series.jsonl", interval=0.1, probe_dir=tmp_path).start()
    time.sleep(0.35)
    times = arrivals.steady(20, 0.6)
    results, _ = asyncio.run(run_open_loop(url, "stub", openloop.specs_for("short", len(times), 11), times))
    time.sleep(0.35)
    collector.stop()
    rows = read_series(tmp_path / "series.jsonl")
    assert all(r.ok for r in results) and len(rows) >= 15
    assert all(r["up"] == 1 and r["scraped"] == 1 for r in rows)
    assert rows[0]["running"] == 0 and rows[0]["finished_total"] == 0
    assert max(r["running"] for r in rows) == 2 and max(r["waiting"] for r in rows) >= 5
    assert max(r["kv_cache"] for r in rows) == 1.0
    finished = [r["finished_total"] for r in rows]
    assert finished == sorted(finished) and finished[-1] == 12                    # a counter never goes down
    last = rows[-1]
    assert last["generation_tokens_total"] == 12 * 11 and last["ttft"]["count"] == last["e2e"]["count"] == 12
    assert last["running"] == 0 and last["waiting"] == 0
    # the server's own histogram shows the queue: the last pair waited five service times
    assert promtext.quantile(0.95, last["queue"]["le"], last["queue"]["cum"]) > 0.75
    assert promtext.quantile(0.5, last["ttft"]["le"], last["ttft"]["cum"]) > 0.4
    # the host's signals are there too (the tests run with a stand-in for nvidia-smi)
    assert last["gpu_util"] == 87.0 and last["gpu_mem_mib"] == 20000.0 and last["gpu_power_w"] == 65.5
    assert 0 < last["write_probe_s"] < 2.0 and not list(tmp_path.glob(".write-probe-*"))
    # ticks are on a grid: no tick is early, and none are caught up in a burst
    gaps = [b["t"] - a["t"] for a, b in zip(rows, rows[1:])]
    assert min(gaps) > 0.05


def test_a_server_that_is_gone_leaves_gaps_not_a_missing_file(tmp_path):
    collector = Collector("http://127.0.0.1:9", tmp_path / "series.jsonl", interval=0.05, http_timeout=0.2)
    assert collector.run(duration=0.3) >= 2
    for row in read_series(tmp_path / "series.jsonl"):
        assert row["up"] == 0 and row["scraped"] == 0 and row["running"] is None and row["ttft"] is None
        assert row["gpu_util"] == 87.0                                             # the host is still recorded


def test_a_server_that_hangs_does_not_stop_the_samples(tmp_path):
    """A listener that accepts connections and never answers: the stall of the second incident review."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    held, stop = [], threading.Event()

    def accept() -> None:
        listener.settimeout(0.1)
        while not stop.is_set():
            try:
                held.append(listener.accept()[0])
            except OSError:
                pass

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        collector = Collector(f"http://127.0.0.1:{listener.getsockname()[1]}", tmp_path / "series.jsonl", interval=0.2, http_timeout=0.15)
        t0 = time.time()
        ticks = collector.run(duration=1.5)
        rows = read_series(tmp_path / "series.jsonl")
    finally:
        stop.set()
        thread.join()
        for s in held:
            s.close()
        listener.close()
    assert ticks == len(rows) >= 3 and time.time() - t0 < 4.0
    assert all(r["up"] == 0 and r["gpu_util"] == 87.0 for r in rows)
    assert all(0.25 <= r["tick_s"] < 1.0 for r in rows)                             # two timeouts per tick, no more


def fake_proc(root: Path, pid: int, name: str, state: str, ppid: int, utime: int, stime: int) -> None:
    (root / str(pid)).mkdir(parents=True)
    fields = [state, ppid, pid, pid, 0, -1, 4194304, 100, 0, 0, 0, utime, stime, 0, 0, 20, 0, 1, 0]
    (root / str(pid) / "stat").write_text(f"{pid} ({name}) " + " ".join(str(x) for x in fields) + "\n")


def test_process_state_is_read_for_the_server_and_its_children(tmp_path):
    proc = tmp_path / "proc"
    fake_proc(proc, 100, "vllm serve", "S", 1, 500, 100)             # a name with a space
    fake_proc(proc, 101, "VLLM::EngineCor", "R", 100, 9000, 1000)
    fake_proc(proc, 102, "pt_data_worker", "D", 101, 10, 0)          # a grandchild, waiting for storage
    fake_proc(proc, 200, "someone (else)", "R", 1, 1, 1)
    ticks = os.sysconf("SC_CLK_TCK")
    assert process_tree([100], proc) == [100, 101, 102]
    assert read_stat(100, proc) == {"name": "vllm serve", "state": "S", "ppid": 1, "cpu_s": round(600 / ticks, 2)}
    assert read_stat(200, proc)["name"] == "someone (else)" and read_stat(999, proc) is None
    row = Collector(None, tmp_path / "s.jsonl", pids=[100], proc_root=proc, gpu=False).sample()
    assert {pid: p["state"] for pid, p in row["procs"].items()} == {"100": "S", "101": "R", "102": "D"}
    assert row["procs"]["101"]["cpu_s"] == round(10000 / ticks, 2) and "up" not in row and "gpu_util" not in row


# ---------- exporter and dashboard ----------

def test_gpu_exporter_serves_what_nvidia_smi_reports():
    import urllib.request

    from observability import gpu_exporter

    samples = promtext.parse(gpu_exporter.render())
    assert promtext.total(samples, "gpubench_gpu_up") == 1
    assert promtext.total(samples, "gpubench_gpu_utilization_percent", gpu="0") == 87.0
    assert promtext.total(samples, "gpubench_gpu_memory_used_mib") == 20000.0
    server = gpu_exporter.serve(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
        assert promtext.total(promtext.parse(body), "gpubench_gpu_temperature_celsius") == 60.0
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/other")
    finally:
        server.shutdown()


def test_dashboard_queries_only_metrics_that_exist():
    import json
    import re

    from observability import gpu_exporter

    dash = json.loads((ROOT / "observability" / "grafana" / "dashboard.json").read_text())
    known = {name for name, _ in gpu_exporter.METRICS}
    for spec in load_map().values():
        known |= {spec["metric"], spec["metric"] + "_total", spec["metric"] + "_bucket"}
    rule_names = {r["name"] for r in __import__("yaml").safe_load((ROOT / "observability" / "rules.yaml").read_text())["rules"]}
    assert len(dash["panels"]) == 11 and len({p["id"] for p in dash["panels"]}) == 11
    for panel in dash["panels"]:
        for target in panel["targets"]:
            used = set(re.findall(r"(?:vllm:|gpubench_)[a-z0-9_]+", target["expr"]))
            assert used and used <= known, (panel["title"], used - known)
        for name in re.findall(r"rule ([A-Za-z]+)", panel["description"]):
            assert name in rule_names, (panel["title"], name)
