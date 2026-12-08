"""One recorded session next to one server: what do the monitoring and the alert rules say while
the server works, while it is frozen, and after it has been killed?

    python -m reliability.session --out session/                       # the stub server
    python -m reliability.session --out session/ --engine vllm --model qwen2.5-7b \\
        --plan configs/plan_full.yaml --prometheus PATH/prometheus

Nothing repairs the server here (that is reliability/drills.py). The session only watches:

  1. start the server, and keep what its /metrics page really serves (metrics-raw.txt)
  2. record it with the collector while open-loop load arrives at one rate after another
  3. with light load still arriving: freeze the server for a while (SIGSTOP), let it continue,
     then kill it
  4. judge the recording with rules.py; if a Prometheus binary is given, let Prometheus scrape the
     same readings and evaluate the same rules while it happens, and set the two side by side

Prometheus is started by this program, listens on localhost only, on a port that was free, keeps
its data in a temporary directory that is removed at the end, and is stopped before the session
ends. It is meant to run inside a batch job, not on a login node.

Status: runs on the stub server. Not yet run on a GPU, and never yet with a real Prometheus.
"""
from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path

import yaml

from gpubench import openloop
from gpubench.servers import Server, free_port, http_json
from observability import rules
from observability import to_prometheus as prom
from observability.collector import Collector, read_series

from . import faults, startup
from .drills import STUB_ARGS, background_load, server_plan
from .supervisor import force_stop


def prometheus_config(export_port: int, interval_s: float = 1.0) -> dict:
    step = prom.duration(interval_s)
    return {"global": {"scrape_interval": step, "scrape_timeout": step, "evaluation_interval": step},
            "rule_files": ["alerts.yml"],
            "scrape_configs": [{"job_name": "gpubench", "honor_timestamps": True, "track_timestamps_staleness": True,
                                "static_configs": [{"targets": [f"127.0.0.1:{export_port}"]}]}]}


class Prometheus:
    """A Prometheus server for the length of one session."""

    def __init__(self, binary: Path, workdir: Path, export_port: int, interval_s: float = 1.0):
        self.binary, self.workdir, self.interval_s = Path(binary).resolve(), workdir, interval_s
        self.port, self.data, self.proc = free_port(), None, None
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "prometheus.yml").write_text(prom.dump(prometheus_config(export_port, interval_s)))
        (workdir / "alerts.yml").write_text(prom.rule_file_text(rules.load(), interval_s))

    def start(self, timeout_s: float = 60.0) -> None:
        self.data = tempfile.mkdtemp(prefix="gpubench-prom-")          # on the machine's own disk
        self.proc = subprocess.Popen(
            [str(self.binary), "--config.file=prometheus.yml", f"--storage.tsdb.path={self.data}",
             f"--web.listen-address=127.0.0.1:{self.port}", "--log.level=warn"],
            cwd=self.workdir, stdout=open(self.workdir / "prometheus.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"prometheus exited with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/-/ready", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError("prometheus was not ready in time")

    def alerts(self, start: float, end: float) -> dict:
        query = urllib.parse.urlencode({"query": "ALERTS", "start": f"{start:.3f}", "end": f"{end:.3f}", "step": prom.duration(self.interval_s)})
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/query_range?{query}", timeout=30) as r:
            return json.loads(r.read())

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.data:
            shutil.rmtree(self.data, ignore_errors=True)


def firing_intervals(answer: dict, step_s: float = 1.0) -> list[dict]:
    """The answer of a range query for ALERTS as intervals in which an alert was firing."""
    out = []
    for series in answer.get("data", {}).get("result", []):
        if series["metric"].get("alertstate") != "firing":
            continue
        times = [float(t) for t, _ in series["values"]]
        first = last = times[0]
        for t in times[1:] + [None]:
            if t is None or t - last > 1.5 * step_s:
                out.append({"rule": series["metric"]["alertname"], "first_seen": first, "last_seen": last})
                first = t
            last = t
    return sorted(out, key=lambda a: (a["first_seen"], a["rule"]))


def side_by_side(mine: list[dict], theirs: list[dict], t0: float) -> list[dict]:
    """Each alert of rules.py with the Prometheus alert of the same rule that overlaps it or is nearest."""
    rows, used = [], set()
    for a in mine:
        end = a["resolved_at"] if a["resolved_at"] is not None else float("inf")
        best = None
        for i, b in enumerate(theirs):
            if b["rule"] == a["rule"] and i not in used and (best is None or abs(b["first_seen"] - a["fired_at"]) < abs(theirs[best]["first_seen"] - a["fired_at"])):
                best = i
        b = theirs[best] if best is not None and theirs[best]["first_seen"] <= end + 10 and theirs[best]["last_seen"] >= a["fired_at"] - 10 else None
        if b is not None:
            used.add(best)
        rows.append({"rule": a["rule"], "rules_py_fired_s": round(a["fired_at"] - t0, 1),
                     "rules_py_resolved_s": None if a["resolved_at"] is None else round(a["resolved_at"] - t0, 1),
                     "prometheus_first_s": None if b is None else round(b["first_seen"] - t0, 1),
                     "prometheus_last_s": None if b is None else round(b["last_seen"] - t0, 1),
                     "fired_later_in_prometheus_s": None if b is None else round(b["first_seen"] - a["fired_at"], 1)})
    for i, b in enumerate(theirs):
        if i not in used:
            rows.append({"rule": b["rule"], "rules_py_fired_s": None, "rules_py_resolved_s": None,
                         "prometheus_first_s": round(b["first_seen"] - t0, 1), "prometheus_last_s": round(b["last_seen"] - t0, 1),
                         "fired_later_in_prometheus_s": None})
    return rows


def run(out: Path, engine: str = "stub", model_name: str = "stub-model", model_path: str | None = None, plan: dict | None = None, *,
        loads: list[tuple[float, float]] = ((5.0, 5.0),), fault_rate: float = 2.0, calm_s: float = 5.0, hang_s: float = 5.0,
        after_hang_s: float = 5.0, after_kill_s: float = 6.0, output_tokens: int = 16, request_timeout_s: float = 30.0,
        start_timeout_s: float = 60.0, prometheus: Path | None = None, interval_s: float = 1.0, gpu: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    events: list[dict] = []
    note = lambda what, **more: events.append({"t": round(time.time(), 3), "what": what, **more})  # noqa: E731
    server = Server(engine, model_name, model_path, {"stub_args": STUB_ARGS, **(plan or {})}, out / "server.log")
    summary: dict = {"engine": engine, "model": model_name, "interval_s": interval_s, "loads": []}
    collector = prometheus_server = None
    try:
        server.start(timeout_s=start_timeout_s)
        note("server ready", startup_s=round(server.startup_s, 2))
        summary["startup_s"] = round(server.startup_s, 3)
        if engine == "vllm":
            summary["startup_phases"] = startup.phases(startup.read_log(out / "server.log"), server.startup_s)
        # what the server's metrics page really serves, to check observability/metrics.yaml against
        with urllib.request.urlopen(f"{server.base_url}/metrics", timeout=10) as r:
            (out / "metrics-raw.txt").write_bytes(r.read())

        export_port = free_port() if prometheus else None
        collector = Collector(server.base_url, out / "series.jsonl", interval=interval_s, probe_dir=out, gpu=gpu,
                              pids_fn=lambda: [server.proc.pid] if server.proc else [], export_port=export_port).start()
        if prometheus:
            prometheus_server = Prometheus(prometheus, out / "prometheus", export_port, interval_s)
            try:
                prometheus_server.start()
                note("prometheus ready")
            except (RuntimeError, OSError) as e:      # the session is worth having without it
                note("prometheus did not start", error=str(e)[:300])
                prometheus_server = None
        time.sleep(calm_s)

        for i, (rate, seconds) in enumerate(loads, 1):
            note("load starts", rate=rate, seconds=seconds)
            s = openloop.run(server.base_url, model_name, {"pattern": "poisson", "rate": rate, "duration_s": seconds, "seed": i},
                             output_tokens=output_tokens, request_timeout_s=request_timeout_s, slo_ttft_s=2.0, out=out / f"load-{i}")
            note("load ended")
            summary["loads"].append({key: s.get(key) for key in ("requests", "ok", "timeouts", "dropped", "other_errors", "peak_in_flight",
                                                                 "backlog_peak", "ttft_from_due_s", "slo")} | {"rate": rate, "seconds": seconds})

        # faults, with light load arriving throughout and nobody repairing anything
        total = calm_s + hang_s + after_hang_s + after_kill_s
        thread, load = background_load(server, fault_rate, total, request_timeout_s, output_tokens)
        time.sleep(calm_s)
        hang = faults.Hang(hang_s)
        hang.inject(server)
        note("frozen (SIGSTOP)", seconds=hang_s)
        time.sleep(hang_s + after_hang_s)
        note("the freeze ended by itself", seconds_ago=after_hang_s)
        faults.Kill().inject(server)
        note("killed (SIGKILL)")
        time.sleep(after_kill_s)
        thread.join(timeout=request_timeout_s + 30)
        hang.clear(server)
        if load.get("results"):
            summary["fault_load"] = {"rate": fault_rate, "requests": len(load["results"]), "failed": sum(1 for r in load["results"] if not r.ok)}
    finally:
        if collector:
            collector.stop()
        end = time.time()
        if prometheus_server:
            try:
                answer = prometheus_server.alerts(events[0]["t"], end)
                (out / "prometheus-alerts.json").write_text(json.dumps(answer) + "\n")
                summary["prometheus_alerts"] = firing_intervals(answer, interval_s)
            except (OSError, ValueError, KeyError) as e:
                note("prometheus could not be asked", error=str(e)[:300])
            prometheus_server.stop()
        force_stop(server)

    rows = read_series(out / "series.jsonl")
    config = rules.load()
    mine = [asdict(a) for a in rules.evaluate(rows, config["rules"])]
    t0 = events[0]["t"]
    summary.update(ticks=len(rows), events=[{**e, "s": round(e["t"] - t0, 1)} for e in events],
                   alerts=[{**a, "fired_s": round(a["fired_at"] - t0, 1), "resolved_s": None if a["resolved_at"] is None else round(a["resolved_at"] - t0, 1)} for a in mine])
    if "prometheus_alerts" in summary:
        summary["side_by_side"] = side_by_side(mine, summary["prometheus_alerts"], t0)
    (out / "session.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", default="stub", choices=["stub", "vllm"])
    ap.add_argument("--model", default="stub-model", help="for vllm: a name in configs/models.yaml (the model must be on disk already)")
    ap.add_argument("--plan", type=Path, default=None, help="a plan file whose vllm_args are used")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--loads", default="5:5", help="open-loop load, rate:seconds[,rate:seconds...] (Poisson arrivals)")
    ap.add_argument("--fault-rate", type=float, default=2.0, help="requests per second while the faults happen")
    ap.add_argument("--calm", type=float, default=5.0, help="seconds of quiet before the load and before the freeze")
    ap.add_argument("--hang", type=float, default=5.0, help="seconds the server is frozen")
    ap.add_argument("--after-hang", type=float, default=5.0)
    ap.add_argument("--after-kill", type=float, default=6.0)
    ap.add_argument("--output-tokens", type=int, default=16)
    ap.add_argument("--request-timeout", type=float, default=30.0)
    ap.add_argument("--start-timeout", type=float, default=60.0)
    ap.add_argument("--prometheus", type=Path, default=None, help="path of a prometheus binary; without it only rules.py judges")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()
    model_path = None
    if args.engine == "vllm":
        from gpubench.runner import download_model      # finds the model on disk; jobs run with HF_HUB_OFFLINE=1
        models = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "models.yaml").read_text())["models"]
        model_path = download_model(models[args.model])[0]
    loads = [tuple(float(x) for x in part.split(":")) for part in args.loads.split(",") if part]
    summary = run(args.out, args.engine, args.model, model_path, {**server_plan(args.plan), "max_model_len": args.max_model_len},
                  loads=loads, fault_rate=args.fault_rate, calm_s=args.calm, hang_s=args.hang, after_hang_s=args.after_hang,
                  after_kill_s=args.after_kill, output_tokens=args.output_tokens, request_timeout_s=args.request_timeout,
                  start_timeout_s=args.start_timeout, prometheus=args.prometheus, gpu=not args.no_gpu)
    print(json.dumps({key: summary.get(key) for key in ("startup_s", "ticks", "loads", "fault_load", "events", "alerts", "side_by_side")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
