"""Fault drills on the stub server: every fault is noticed, acted on, and the recovery is checked with real requests."""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gpubench.servers import Server, http_json
from reliability import drills, faults
from reliability.supervisor import Policy, Supervisor, force_stop, probe

ROOT = Path(__file__).resolve().parent.parent
FAST = dict(interval_s=0.2, probe_timeout_s=1.0, fail_after=2, slow_s=0.4, verify_requests=3, start_timeout_s=20.0, max_restarts=4, backoff_s=0.3)
OPTIONS = {"settle_s": 0.6, "limit_s": 25.0, "hang_s": 20.0, "slow_delay_s": 0.6, "hold_s": 1.0}


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


@pytest.fixture
def server(tmp_path):
    made = []

    def make(cls=Server, *stub_args: str) -> Server:
        s = cls("stub", "stub-model", None, {"stub_args": ["--ttft-base=0.02", "--token-interval=0.002", *stub_args]}, tmp_path / "server.log")
        s.start(timeout_s=20)
        made.append(s)
        return s

    yield make
    for s in made:
        force_stop(s)


def wait_closed(supervisor: Supervisor, seconds: float = 25.0):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if supervisor.incidents and not supervisor.incidents[-1].open:
            return supervisor.incidents[-1]
        time.sleep(0.02)
    raise AssertionError(f"incident not closed: {supervisor.events[-5:]}")


# ---------- the stub's fault hooks ----------

def test_stub_fails_the_share_of_requests_it_is_told_to(stub):
    url = stub("--ttft-base=0.01", "--token-interval=0.001")
    assert post(f"{url}/fault", {"error_share": 0.25}) == {"error_share": 0.25, "extra_delay_s": 0.0}
    outcomes = [probe(url, "stub", 2.0)[2] for _ in range(20)]
    assert outcomes.count("HTTP 500") == 5 and outcomes.count(None) == 15         # exactly the share, not a random draw
    post(f"{url}/fault", {"extra_delay_s": 0.5})
    ok, seconds, reason = probe(url, "stub", 2.0)
    assert ok and seconds > 0.5 and reason is None
    assert probe(url, "stub", 0.2)[2] == "timeout"
    post(f"{url}/fault", {})
    assert probe(url, "stub", 2.0)[1] < 0.4


def test_stub_refuses_to_start_while_the_marker_exists(tmp_path):
    marker = tmp_path / "held"
    marker.write_text("x")
    run = subprocess.run([sys.executable, "-m", "gpubench.stub_server", "--port", "1", f"--fail-start-file={marker}"],
                         cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert run.returncode == 1 and "out of memory" in run.stdout + run.stderr


# ---------- the probe ----------

def test_probe_is_a_real_request_and_names_what_went_wrong(stub):
    url = stub("--ttft-base=0.01", "--token-interval=0.001")
    ok, seconds, reason = probe(url, "stub", 2.0)
    assert ok and reason is None and 0 < seconds < 1.0
    metrics = urllib.request.urlopen(f"{url}/metrics").read().decode()
    counted = [line for line in metrics.splitlines() if line.startswith("vllm:request_success_total")]
    assert float(counted[0].split()[-1]) == 1.0                                    # the server generated an answer for it
    assert probe("http://127.0.0.1:9", "stub", 1.0)[2] == "refused"
    post(f"{url}/fault", {"error_share": 1.0})
    assert probe(url, "stub", 2.0)[2] == "HTTP 500"
    assert urllib.request.urlopen(f"{url}/health", timeout=2).status == 200        # /health still says all is well


# ---------- the supervisor ----------

def test_a_healthy_server_is_left_alone(server):
    s = server()
    pid = s.proc.pid
    supervisor = Supervisor(s, Policy(**FAST)).start()
    time.sleep(1.5)
    supervisor.stop()
    assert supervisor.incidents == [] and supervisor.probes >= 5 and s.proc.pid == pid
    assert [e for e in supervisor.events if e["kind"] != "probe_failed"] == []


def test_one_bad_probe_is_not_an_incident(server):
    s = server()
    supervisor = Supervisor(s, Policy(**{**FAST, "interval_s": 0.3})).start()
    time.sleep(0.45)
    post(f"{s.base_url}/fault", {"error_share": 1.0})
    time.sleep(0.2)                                                               # one probe falls into this window
    post(f"{s.base_url}/fault", {})
    time.sleep(1.0)
    supervisor.stop()
    assert supervisor.incidents == [] and len([e for e in supervisor.events if e["kind"] == "probe_failed"]) <= 1


@pytest.mark.parametrize("fault, reason, failed_restarts", [
    ("kill", "process exited", 0), ("hang", "timeout", 0), ("errors", "HTTP 500", 0), ("slow", "slow", 0), ("start-failure", "process exited", 1),
])
def test_every_fault_is_detected_and_the_server_recovers(tmp_path, fault, reason, failed_restarts):
    record = drills.one_repeat(fault, 0, tmp_path / fault, Policy(**FAST), OPTIONS)
    assert record["healthy_before"] and record["detected"] and record["recovered"] and not record["gave_up"]
    assert record["reason"].startswith(reason), record["reason"]
    assert 0 <= record["mttd_s"] < record["mttr_s"] < 20 and record["repair_s"] == pytest.approx(record["mttr_s"] - record["mttd_s"], abs=0.01)
    assert record["verified_requests"] == 3
    assert record["restarts_failed"] >= failed_restarts and record["restarts"] == record["restarts_failed"] + 1
    kinds = [e["kind"] for e in record["events"]]
    assert kinds.index("detected") < kinds.index("restart_started") < kinds.index("restart_ok") < kinds.index("recovered")
    if fault in ("hang", "slow"):                     # a server that is alive: only requests show the fault, and only after two of them
        assert record["mttd_s"] >= 2 * (FAST["slow_s"] if fault == "slow" else FAST["probe_timeout_s"]) - 0.05
    if fault == "kill":
        assert record["mttd_s"] <= FAST["interval_s"] + 0.3
    assert 0 <= record["phase_s"] <= FAST["interval_s"]


def test_injection_is_not_tied_to_the_probe_rhythm():
    import random

    phases = [random.Random(f"0-kill-{i}").uniform(0.0, 0.5) for i in range(5)]
    assert max(phases) - min(phases) > 0.15 and phases == [random.Random(f"0-kill-{i}").uniform(0.0, 0.5) for i in range(5)]


def test_hang_replaces_the_stopped_process(server):
    s = server()
    old = s.proc.pid
    supervisor = Supervisor(s, Policy(**FAST)).start()
    time.sleep(0.5)
    fault = faults.Hang(20.0)
    fault.inject(s)
    assert s.alive()                                                              # the process exists the whole time
    incident = wait_closed(supervisor)
    fault.clear(s)
    supervisor.stop()
    assert incident.recovered_at and incident.reason == "timeout" and s.proc.pid != old and probe(s.base_url, s.model_name, 2.0)[0]


class StaysBroken(Server):
    """A server that comes up after every restart, answers /health, and fails every request."""
    def start(self, timeout_s: float = 1500.0) -> None:
        super().start(timeout_s)
        if getattr(self, "broken", False):
            http_json(f"{self.base_url}/fault", {"error_share": 1.0})


def test_a_restart_that_does_not_fix_the_service_is_not_a_recovery(server):
    s = server(StaysBroken)
    supervisor = Supervisor(s, Policy(**{**FAST, "max_restarts": 2})).start()
    time.sleep(0.5)
    s.broken = True
    faults.Errors(1.0).inject(s)
    incident = wait_closed(supervisor)
    supervisor.stop()
    assert incident.recovered_at is None and incident.gave_up_at and incident.verified_requests == 0
    assert [r["ok"] for r in incident.restarts] == [True, True]                    # both restarts "worked"
    assert s.alive() and urllib.request.urlopen(f"{s.base_url}/health", timeout=2).status == 200
    assert supervisor.events[-1]["kind"] == "gave_up" and "recovered" not in [e["kind"] for e in supervisor.events]


class BrokenOnce(StaysBroken):
    def start(self, timeout_s: float = 1500.0) -> None:
        super().start(timeout_s)
        self.broken = False                                                        # the second restart comes up clean


def test_recovery_counts_from_the_restart_that_worked(server):
    s = server(BrokenOnce)
    supervisor = Supervisor(s, Policy(**FAST)).start()
    time.sleep(0.5)
    s.broken = True
    faults.Errors(1.0).inject(s)
    incident = wait_closed(supervisor)
    supervisor.stop()
    assert incident.recovered_at and len(incident.restarts) == 2 and incident.verified_requests == 3
    assert incident.recovered_at > incident.restarts[1]["started_at"] + incident.restarts[1]["seconds"]


def test_gives_up_when_the_server_cannot_be_started(tmp_path):
    record = drills.one_repeat("start-failure", 0, tmp_path / "w", Policy(**{**FAST, "max_restarts": 2}), {**OPTIONS, "hold_s": 30.0, "limit_s": 15.0})
    assert record["detected"] and not record["recovered"] and record["gave_up"]
    assert record["mttr_s"] is None and record["restarts"] == record["restarts_failed"] == 2
    assert "out of memory" in [e for e in record["events"] if e["kind"] == "restart_failed"][0]["error"]


# ---------- what the users saw ----------

def test_background_load_shows_the_outage_and_nothing_fails_after_recovery(tmp_path):
    options = {**OPTIONS, "load_rate": 20.0, "load_after_s": 5.0, "load_timeout_s": 2.0, "settle_s": 1.0}
    record = drills.one_repeat("kill", 0, tmp_path / "w", Policy(**FAST), options)
    load = record["load"]
    assert record["recovered"] and load["requests"] == 120
    assert load["failed_during_incident"] >= 1 and load["failed_after_recovery"] == 0 and load["failed_before_injection"] <= 2
    assert load["failed_during_incident"] <= load["due_during_incident"] <= 20 * record["mttr_s"] + 2
    assert load["due_before_injection"] + load["due_during_incident"] + load["due_after_recovery"] == 120 and load["due_after_recovery"] >= 40


# ---------- the report ----------

def record(fault, mttd, mttr, **more):
    base = {"fault": fault, "detected": mttd is not None, "recovered": mttr is not None, "gave_up": mttd is not None and mttr is None,
            "mttd_s": mttd, "mttr_s": mttr, "reason": "timeout (x)" if mttd is not None else None, "restarts_failed": 0}
    return {**base, **more}


def test_report_gives_distributions_and_counts():
    load = {"due_before_injection": 20, "due_during_incident": 10, "due_after_recovery": 30,
            "failed_before_injection": 1, "failed_during_incident": 7, "failed_after_recovery": 0}
    rep = drills.report([record("hang", 2.0, 4.0, load=load), record("hang", 2.2, 9.0, load=load, restarts_failed=2), record("hang", 2.1, None),
                         record("kill", None, None)])
    hang = rep["hang"]
    assert (hang["repeats"], hang["detected"], hang["recovered"], hang["gave_up"], hang["restarts_failed"]) == (3, 3, 2, 1, 2)
    assert hang["mttd_s"] == {"min": 2.0, "median": 2.1, "max": 2.2, "values": [2.0, 2.2, 2.1]}
    assert hang["mttr_s"]["values"] == [4.0, 9.0] and hang["reasons"] == ["timeout"]
    assert (hang["requests_failed_during_incidents"], hang["requests_due_during_incidents"], hang["requests_failed_before_injection"]) == (14, 20, 2)
    assert rep["kill"]["detected"] == 0 and rep["kill"]["mttd_s"] is None
    text = drills.report_md(rep, "Header.")
    assert text.startswith("Header.\n\n| Fault |") and "| hang | 3 | 3 | 2 | 2.10 (2.00 to 2.20) | 6.50 (4.00 to 9.00) | 2 | timeout | 14 of 20 | 0 of 60 |" in text
    assert "| kill | 1 | 0 | 0 | none | none | 0 | not detected | 0 of 0 | 0 of 0 |" in text


def test_drills_from_the_command_line(tmp_path):
    out = tmp_path / "drills"
    run = subprocess.run([sys.executable, "-m", "reliability.drills", "--out", str(out), "--faults", "kill,errors", "--repeats", "2",
                          "--interval", "0.2", "--probe-timeout", "1", "--load-rate", "0"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    records = [json.loads(line) for line in (out / "incidents.jsonl").read_text().splitlines()]
    assert [(r["fault"], r["repeat"]) for r in records] == [("kill", 0), ("kill", 1), ("errors", 0), ("errors", 1)]
    rep = json.loads((out / "report.json").read_text())
    assert rep["faults"]["errors"]["recovered"] == 2 and rep["setup"]["policy"]["fail_after"] == 2
    assert "| kill | 2 | 2 | 2 |" in (out / "report.md").read_text()


def test_faults_that_need_the_stub_are_refused_on_a_real_engine(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs the stub"):
        monkeypatch.setattr(Server, "start", lambda self, timeout_s=0: pytest.fail("the server must not be started"))
        drills.one_repeat("errors", 0, tmp_path / "w", Policy(**FAST), {"engine": "vllm", "model_name": "m", "model_path": "/models/m", "plan": {}})
