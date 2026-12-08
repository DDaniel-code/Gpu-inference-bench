"""The recorded session (reliability/session.py) on the stub server, the collector's exporter, and
the handling of a Prometheus server, which is played here by a small script."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import yaml

from gpubench.servers import free_port
from observability import export, promtext, rules, to_prometheus as prom
from observability.cases import expand
from reliability import drills, session

ROOT = Path(__file__).resolve().parent.parent


def test_a_reading_as_prometheus_text():
    row = {"t": 12.5, "tick_s": 0.01, "up": 1, "running": 2.0, "waiting": 1.0, "kv_cache": None, "generation_tokens_total": 640.0,
           "ttft": expand("ttft", "0.2*5x1")[0], "procs": {"7": {"name": "p", "state": "D", "cpu_s": 0.0}}}
    text = export.render(row)
    samples = {(s.name, s.label("le")): s.value for s in promtext.parse(text)}
    assert samples[("gpubench_up", None)] == 1 and samples[("gpubench_in_flight", None)] == 3          # derived, as in rules.py
    assert samples[("gpubench_procs_blocked", None)] == 1 and ("gpubench_procs", None) not in samples
    assert ("gpubench_kv_cache", None) not in samples and ("gpubench_tick_s", None) not in samples    # a failed reading is left out
    assert samples[("gpubench_ttft_bucket", "0.25")] == 5 and samples[("gpubench_ttft_bucket", "+Inf")] == 5
    assert "# TYPE gpubench_generation_tokens_total counter" in text and "# TYPE gpubench_ttft histogram" in text
    assert all(line.endswith(" 12500") for line in text.splitlines() if not line.startswith("#"))       # the time of the reading
    # every signal a rule reads from the collector has the name the translated rule uses
    for alert in prom.rule_file(rules.load())["groups"][0]["rules"]:
        assert "gpubench_" in alert["expr"]
    assert export.render(None) == ""


def test_exporter_serves_the_latest_reading_on_localhost():
    port, latest = free_port(), {"row": None}
    server = export.serve(lambda: latest["row"], port)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert server.server_address[0] == "127.0.0.1"
        latest["row"] = {"t": 1.0, "up": 0}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            assert "gpubench_up 0.0 1000" in r.read().decode()
    finally:
        server.shutdown()
        server.server_close()


def test_prometheus_config_scrapes_localhost_and_keeps_the_readings_times():
    config = session.prometheus_config(9123)
    assert config["global"] == {"scrape_interval": "1s", "scrape_timeout": "1s", "evaluation_interval": "1s"}
    scrape = config["scrape_configs"][0]
    assert scrape["static_configs"] == [{"targets": ["127.0.0.1:9123"]}] and scrape["honor_timestamps"] and scrape["track_timestamps_staleness"]
    assert config["rule_files"] == ["alerts.yml"]


ANSWER = {"status": "success", "data": {"resultType": "matrix", "result": [
    {"metric": {"__name__": "ALERTS", "alertname": "ServerDown", "alertstate": "pending"}, "values": [[100, "1"], [101, "1"], [102, "1"]]},
    {"metric": {"__name__": "ALERTS", "alertname": "ServerDown", "alertstate": "firing"},
     "values": [[103, "1"], [104, "1"], [105, "1"], [120, "1"], [121, "1"]]},
    {"metric": {"__name__": "ALERTS", "alertname": "GpuHot", "alertstate": "firing"}, "values": [[50, "1"]]}]}}


def test_firing_intervals_and_the_side_by_side():
    theirs = session.firing_intervals(ANSWER)
    assert theirs == [{"rule": "GpuHot", "first_seen": 50.0, "last_seen": 50.0}, {"rule": "ServerDown", "first_seen": 103.0, "last_seen": 105.0},
                      {"rule": "ServerDown", "first_seen": 120.0, "last_seen": 121.0}]
    mine = [{"rule": "ServerDown", "fired_at": 102.4, "resolved_at": 106.0}, {"rule": "ServerDown", "fired_at": 119.5, "resolved_at": None},
            {"rule": "TokensStopped", "fired_at": 70.0, "resolved_at": 72.0}]
    rows = session.side_by_side(mine, theirs, t0=100.0)
    assert [(r["rule"], r["rules_py_fired_s"], r["prometheus_first_s"], r["fired_later_in_prometheus_s"]) for r in rows] == [
        ("ServerDown", 2.4, 3.0, 0.6), ("ServerDown", 19.5, 20.0, 0.5), ("TokensStopped", -30.0, None, None), ("GpuHot", None, -50.0, None)]


FAKE_PROMETHEUS = '''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
host, port = args["web.listen-address"].split(":")
assert host == "127.0.0.1"
open("started-with.json", "w").write(json.dumps(args))
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok" if self.path == "/-/ready" else json.dumps({answer}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
HTTPServer((host, int(port)), H).serve_forever()
'''


def test_session_on_the_stub_with_a_stand_in_for_prometheus(tmp_path):
    fake = tmp_path / "prometheus"
    fake.write_text(FAKE_PROMETHEUS.format(python=sys.executable, answer=json.dumps(ANSWER)))
    fake.chmod(0o755)
    out = tmp_path / "session"
    s = session.run(out, loads=[(5.0, 2.0)], calm_s=1.0, hang_s=10.0, after_hang_s=5.0, after_kill_s=5.0, request_timeout_s=3.0,
                    prometheus=fake, gpu=False)
    # what was recorded
    assert (out / "metrics-raw.txt").read_text().startswith("# TYPE vllm:num_requests_running")
    assert s["ticks"] >= 10 and s["loads"][0]["requests"] > 0 and s["loads"][0]["ok"] == s["loads"][0]["requests"]
    assert [e["what"] for e in s["events"]] == ["server ready", "prometheus ready", "load starts", "load ended", "frozen (SIGSTOP)",
                                                "the freeze ended by itself", "killed (SIGKILL)"]
    # the freeze and the kill are both seen as the server being down; the first ends, the second does not
    # (the freeze is 10 s long because a frozen server stretches the collector's tick to 3 s: two time limits of 1 s.
    #  With a shorter freeze only two readings fall into it, and whether they are 3 s apart is decided by milliseconds.)
    down = [a for a in s["alerts"] if a["rule"] == "ServerDown"]
    frozen, killed = (next(e["s"] for e in s["events"] if e["what"].startswith(w)) for w in ("frozen", "killed"))
    assert len(down) == 2 and frozen < down[0]["fired_s"] < killed and down[0]["resolved_s"] is not None
    assert down[1]["fired_s"] > killed and down[1]["resolved_s"] is None
    assert s["fault_load"]["failed"] > 0
    # Prometheus: started on localhost with its own files, asked, and stopped; its data directory is gone
    started = json.loads((out / "prometheus" / "started-with.json").read_text())
    assert started["web.listen-address"].startswith("127.0.0.1:") and started["config.file"] == "prometheus.yml"
    assert not Path(started["storage.tsdb.path"]).exists()
    config = yaml.safe_load((out / "prometheus" / "prometheus.yml").read_text())
    assert config["scrape_configs"][0]["static_configs"][0]["targets"][0].startswith("127.0.0.1:")
    assert yaml.safe_load((out / "prometheus" / "alerts.yml").read_text()) == prom.rule_file(rules.load())
    assert [a["rule"] for a in s["prometheus_alerts"]] == ["GpuHot", "ServerDown", "ServerDown"] and s["side_by_side"]
    assert json.loads((out / "session.json").read_text())["ticks"] == s["ticks"]
    assert not list(out.glob(".write-probe-*"))


def test_session_goes_on_when_prometheus_does_not_start(tmp_path):
    broken = tmp_path / "prometheus"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    s = session.run(tmp_path / "session", loads=[(5.0, 1.0)], calm_s=0.5, hang_s=1.0, after_hang_s=1.0, after_kill_s=1.0,
                    request_timeout_s=2.0, prometheus=broken, gpu=False)
    assert "prometheus did not start" in [e["what"] for e in s["events"]] and "prometheus_alerts" not in s and s["ticks"] > 0


def test_drills_take_the_server_settings_of_a_plan():
    plan = drills.server_plan(ROOT / "configs" / "plan_full.yaml")
    assert "--gpu-memory-utilization=0.90" in plan["vllm_args"] and set(plan) <= {"vllm_args", "hf"} and drills.server_plan(None) == {}
