"""Fault drills: break the server on purpose, several times, and measure detection and recovery.

    python -m reliability.drills --out drills/ --repeats 5                 # all faults, on the stub server
    python -m reliability.drills --out drills/ --faults kill,hang --repeats 3

Against a real server (kill, hang and memory-held; run once on a GPU, results/reliability/a40/):

    python -m reliability.drills --out drills/ --faults kill,hang --repeats 3 --engine vllm \\
        --model-name NAME --model-path PATH --start-timeout 900 --limit 1200 --probe-timeout 10 --slow 5

One repeat: start a healthy server and its supervisor, send steady open-loop load, inject the fault
(at a moment that falls on a different part of the supervisor's probe interval each time), wait until the supervisor has closed the incident (or given up, or the time limit passed), then stop
everything. The times come from three clocks that are all the wall clock of this machine: the
moment of injection (this module), detection and recovery (reliability/supervisor.py), and each
request's due time and outcome (the load generator).

  MTTD   injection -> the supervisor declares the server failed
  MTTR   injection -> the supervisor has seen `verify_requests` correct answers in a row from the
         restarted server (not: the process is up again)
  phases the parts of the MTTR, which add up to it: detect, starts that failed and the pauses after
         them, stopping the old processes, starting until the server reports ready, the first
         correct answer, the rest of the verification. For a vLLM server the start is split further
         from its log (reliability/startup.py)
  failed requests   requests of the background load that failed or got no answer, by when they were
                    due: before the injection (open when the fault hit), between injection and
                    recovery, and after the supervisor had declared the server recovered. The last
                    number is the check on the supervisor: it should be zero.

Writes incidents.jsonl (one record per repeat), report.json and report.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import threading
import time
from pathlib import Path

from gpubench import arrivals, openloop
from gpubench.client import run_open_loop
from gpubench.servers import Server

from . import faults, startup
from .supervisor import Policy, Supervisor, force_stop

PHASES = ("detect_s", "failed_starts_s", "stop_s", "start_s", "first_answer_s", "verify_s")
STUB_ARGS = ["--ttft-base=0.02", "--token-interval=0.002"]


def make_fault(name: str, workdir: Path, options: dict) -> faults.Fault:
    if name == "kill":
        return faults.Kill()
    if name == "hang":
        return faults.Hang(options.get("hang_s", 30.0))
    if name == "errors":
        return faults.Errors(options.get("error_share", 1.0))
    if name == "slow":
        return faults.Slow(options.get("slow_delay_s", 5.0))
    if name == "memory-held":
        return faults.MemoryHeld(workdir / "gpu-memory-held", options.get("hold_s", 5.0), hog_args=options.get("hog_args"))
    raise ValueError(f"unknown fault {name!r}")


def background_load(server: Server, rate: float, seconds: float, timeout_s: float, output_tokens: int) -> tuple[threading.Thread, dict]:
    """Steady open-loop load in a thread. The result dict is filled when the thread ends."""
    result: dict = {}
    times = arrivals.steady(rate, seconds)

    def work() -> None:
        result["t_origin"] = time.time()
        specs = openloop.specs_for("short", len(times), output_tokens)
        result["results"], result["wall_s"] = asyncio.run(run_open_loop(server.base_url, server.model_name, specs, times, timeout_s))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread, result


def one_repeat(fault_name: str, repeat: int, workdir: Path, policy: Policy, options: dict) -> dict:
    """Run one repeat of one fault and return its incident record."""
    workdir.mkdir(parents=True, exist_ok=True)
    fault = make_fault(fault_name, workdir, options)
    plan = {"stub_args": [*options.get("stub_args", STUB_ARGS), f"--fail-start-file={workdir / 'gpu-memory-held'}"]}
    server = Server(options.get("engine", "stub"), options.get("model_name", "stub-model"), options.get("model_path"),
                    {**options.get("plan", {}), **plan}, workdir / "server.log")
    if fault.stub_only and server.engine != "stub":
        raise ValueError(f"fault {fault_name!r} needs the stub server")
    record = {"fault": fault_name, "repeat": repeat, "engine": server.engine}
    server.start(timeout_s=policy.start_timeout_s)
    record["startup_s"] = round(server.startup_s, 3)
    if server.engine == "vllm":
        # the first start in this repeat, to set against the restart: is a restart on the same node faster?
        try:
            record["first_start_phases"] = startup.phases(startup.read_log(workdir / "server.log"), server.startup_s)
        except OSError:
            record["first_start_phases"] = None
    supervisor = Supervisor(server, policy, workdir).start()
    # The fault is injected at a moment that is not tied to the supervisor's probe rhythm: a different
    # part of the probe interval in every repeat, from a seed so that a run can be repeated.
    phase = random.Random(f"{options.get('seed', 0)}-{fault_name}-{repeat}").uniform(0.0, policy.interval_s)
    settle, limit = options.get("settle_s", 2.0) + phase, options.get("limit_s", 60.0)
    record["phase_s"] = round(phase, 3)
    load_thread, load = (None, {})
    if options.get("load_rate"):
        load_thread, load = background_load(server, options["load_rate"], settle + options.get("load_after_s", 10.0),
                                            options.get("load_timeout_s", 5.0), options.get("output_tokens", 8))
    try:
        time.sleep(settle)
        healthy_before = not supervisor.incidents
        injected = time.time()
        fault.inject(server)
        while time.time() - injected < limit:
            if supervisor.incidents and not supervisor.incidents[-1].open:
                break
            time.sleep(0.02)
        if load_thread:
            load_thread.join(timeout=options.get("load_after_s", 10.0) + options.get("load_timeout_s", 5.0) + 30)
    finally:
        fault.clear(server)
        supervisor.stop()
        force_stop(server)
    incident = supervisor.incidents[-1] if supervisor.incidents else None
    recovered = bool(incident and incident.recovered_at)
    record.update({
        "healthy_before": healthy_before, "injected_at": round(injected, 3),
        "detected": incident is not None, "recovered": recovered,
        "reason": incident.reason if incident else None,
        "mttd_s": round(incident.detected_at - injected, 3) if incident else None,
        "mttr_s": round(incident.recovered_at - injected, 3) if recovered else None,
        "repair_s": round(incident.recovered_at - incident.detected_at, 3) if recovered else None,
        "phases": incident.phases(injected) if incident else None,
        "restarts": len(incident.restarts) if incident else 0,
        "restart_log": incident.restarts if incident else [],
        "restarts_failed": sum(1 for r in incident.restarts if not r["ok"]) if incident else 0,
        "verified_requests": incident.verified_requests if incident else 0,
        "gave_up": bool(incident and incident.gave_up_at),
        "probes": supervisor.probes, "events": supervisor.events,
    })
    if recovered and server.engine == "vllm":
        # what the start that worked consisted of, from the server's own log (reliability/startup.py)
        last = incident.restarts[-1]
        try:
            record["startup_phases"] = startup.phases(startup.read_log(workdir / last["log"]), last["start_s"])
        except OSError:
            record["startup_phases"] = None
    if load.get("results"):
        end = incident.recovered_at if recovered else float("inf")
        due = lambda r: load["t_origin"] + r.t_due  # noqa: E731
        failed = [r for r in load["results"] if not r.ok]
        record["load"] = {
            "rate": options["load_rate"], "requests": len(load["results"]),
            "due_before_injection": sum(1 for r in load["results"] if due(r) < injected),
            "due_during_incident": sum(1 for r in load["results"] if injected <= due(r) < end),
            "due_after_recovery": sum(1 for r in load["results"] if due(r) >= end),
            # a request that was due just before the fault and still open when it hit fails too
            "failed_before_injection": sum(1 for r in failed if due(r) < injected),
            "failed_during_incident": sum(1 for r in failed if injected <= due(r) < end),
            "failed_after_recovery": sum(1 for r in failed if due(r) >= end),
            # how they failed: no complete answer in time, never sent (client backlog full), or refused / error
            "timeouts": sum(1 for r in failed if r.timed_out), "dropped": sum(1 for r in failed if r.dropped),
            "other_errors": sum(1 for r in failed if not r.timed_out and not r.dropped),
        }
    return record


def spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"min": round(min(values), 2), "median": round(statistics.median(values), 2), "max": round(max(values), 2),
            "values": [round(v, 2) for v in values]}


def report(records: list[dict]) -> dict:
    out = {}
    for name in dict.fromkeys(r["fault"] for r in records):
        mine = [r for r in records if r["fault"] == name]
        loads = [r["load"] for r in mine if "load" in r]
        out[name] = {
            "repeats": len(mine), "detected": sum(r["detected"] for r in mine), "recovered": sum(r["recovered"] for r in mine),
            "gave_up": sum(r["gave_up"] for r in mine),
            "mttd_s": spread([r["mttd_s"] for r in mine if r["mttd_s"] is not None]),
            "mttr_s": spread([r["mttr_s"] for r in mine if r["mttr_s"] is not None]),
            "restarts_failed": sum(r["restarts_failed"] for r in mine),
            # where the time to recover went: the median of each part (the parts of one repeat add up, medians need not)
            "phases_s": {key: abs(round(statistics.median(r["phases"][key] for r in mine if r.get("phases")), 2))
                         for key in PHASES} if any(r.get("phases") for r in mine) else None,
            "reasons": sorted({r["reason"].split(" (")[0] for r in mine if r["reason"]}),
            "requests_due_during_incidents": sum(x["due_during_incident"] for x in loads),
            "requests_failed_during_incidents": sum(x["failed_during_incident"] for x in loads),
            "requests_failed_before_injection": sum(x["failed_before_injection"] for x in loads),
            "requests_failed_after_recovery": sum(x["failed_after_recovery"] for x in loads),
            "requests_due_after_recovery": sum(x["due_after_recovery"] for x in loads),
        }
    return out


def report_md(rep: dict, header: str) -> str:
    def cell(s: dict | None) -> str:
        return "none" if s is None else f"{s['median']:.2f} ({s['min']:.2f} to {s['max']:.2f})"

    lines = [header, "",
             "| Fault | Repeats | Detected | Recovered | Seconds to detect: median (range) | Seconds to recover: median (range) | Restarts that failed | Detected as | Requests failed during the incidents | Requests failed after recovery was declared |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rep.items():
        lines.append(f"| {name} | {r['repeats']} | {r['detected']} | {r['recovered']} | {cell(r['mttd_s'])} | {cell(r['mttr_s'])} | "
                     f"{r['restarts_failed']} | {', '.join(r['reasons']) or 'not detected'} | "
                     f"{r['requests_failed_during_incidents']} of {r['requests_due_during_incidents']} | "
                     f"{r['requests_failed_after_recovery']} of {r['requests_due_after_recovery']} |")
    lines += ["", "Where the time to recover went, median seconds of each part:", "",
              "| Fault | Detect | Starts that failed, and pauses | Stop the old processes | Start until ready | First correct answer | Rest of the verification |",
              "|---|---|---|---|---|---|---|"]
    for name, r in rep.items():
        if r.get("phases_s"):
            lines.append(f"| {name} | " + " | ".join(f"{r['phases_s'][key]:.2f}" for key in PHASES) + " |")
    return "\n".join(lines) + "\n"


def run(out: Path, fault_names: list[str], repeats: int, policy: Policy, options: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with open(out / "incidents.jsonl", "w") as f:
        for name in fault_names:
            for i in range(repeats):
                record = one_repeat(name, i, out / "work" / f"{name}-{i}", policy, options)
                records.append(record)
                f.write(json.dumps(record) + "\n")
                f.flush()
                print(f"{name} #{i + 1}: detected {record['mttd_s']} s, recovered {record['mttr_s']} s, as {record['reason']}", flush=True)
    setup = {"policy": vars(policy), "options": {k: v for k, v in options.items() if k not in ("plan", "model_path")}, "repeats": repeats}   # no local paths in the record
    return write_report(out, records, setup)


def write_report(out: Path, records: list[dict], setup: dict) -> dict:
    """report.json and report.md from the records. Also used to rewrite them when only the report's form changed."""
    rep, policy = report(records), setup["policy"]
    (out / "report.json").write_text(json.dumps({"setup": setup, "faults": rep}, indent=2) + "\n")
    header = (f"Fault drills on the {setup['options'].get('engine', 'stub')} server: {setup['repeats']} repeats per fault, probe every "
              f"{policy['interval_s']} s with a timeout of {policy['probe_timeout_s']} s, failed after {policy['fail_after']} bad probes in a row, "
              f"recovered after {policy['verify_requests']} correct answers in a row.")
    (out / "report.md").write_text(report_md(rep, header))
    return rep


def server_plan(path: Path | None) -> dict:
    """The settings of a plan file that concern how the server is started."""
    if path is None:
        return {}
    import yaml
    plan = yaml.safe_load(Path(path).read_text())
    return {key: plan[key] for key in ("vllm_args", "hf") if key in plan}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rewrite-report", action="store_true", help="run nothing: rebuild report.json and report.md in --out from its incidents.jsonl")
    ap.add_argument("--faults", default="kill,hang,errors,slow,memory-held")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--probe-timeout", type=float, default=2.0)
    ap.add_argument("--fail-after", type=int, default=2)
    ap.add_argument("--slow", type=float, default=1.0, help="a probe slower than this many seconds counts as failed")
    ap.add_argument("--verify", type=int, default=3)
    ap.add_argument("--load-rate", type=float, default=10.0, help="requests per second of background load (0: none)")
    ap.add_argument("--slow-delay", type=float, default=1.5, help="seconds added to every first token in the slow fault")
    ap.add_argument("--seed", type=int, default=0, help="for the moment of injection within the probe interval")
    ap.add_argument("--hang", type=float, default=30.0, help="seconds the hang fault lasts if nobody intervenes")
    ap.add_argument("--hold", type=float, default=5.0, help="seconds for which the GPU's memory is held in the memory-held fault")
    real = ap.add_argument_group("a real server instead of the stub (kill, hang and memory-held; run once on a GPU)")
    real.add_argument("--engine", default="stub", choices=["stub", "vllm", "hf"])
    real.add_argument("--model-name", default="stub-model")
    real.add_argument("--model-path", default=None)
    real.add_argument("--max-model-len", type=int, default=4096)
    real.add_argument("--start-timeout", type=float, default=30.0, help="seconds a (re)start may take")
    real.add_argument("--limit", type=float, default=60.0, help="seconds to wait for the incident to close")
    real.add_argument("--max-restarts", type=int, default=5)
    real.add_argument("--plan", type=Path, default=None, help="a plan file (configs/plan_*.yaml): its vllm_args and hf settings are used for the server")
    real.add_argument("--load-after", type=float, default=12.0, help="seconds the background load goes on after the injection (longer than a recovery takes)")
    real.add_argument("--load-timeout", type=float, default=5.0, help="seconds a request of the background load may take")
    args = ap.parse_args()
    if args.rewrite_report:
        records = [json.loads(line) for line in (args.out / "incidents.jsonl").read_text().splitlines() if line.strip()]
        write_report(args.out, records, json.loads((args.out / "report.json").read_text())["setup"])
        print((args.out / "report.md").read_text())
        return 0
    policy = Policy(interval_s=args.interval, probe_timeout_s=args.probe_timeout, fail_after=args.fail_after, slow_s=args.slow,
                    verify_requests=args.verify, start_timeout_s=args.start_timeout, max_restarts=args.max_restarts, backoff_s=1.0)
    options = {"engine": args.engine, "model_name": args.model_name, "model_path": args.model_path, "limit_s": args.limit,
               "plan": {**server_plan(args.plan), "max_model_len": args.max_model_len},
               "load_rate": args.load_rate, "hang_s": args.hang, "hold_s": args.hold, "slow_delay_s": args.slow_delay, "seed": args.seed,
               "load_after_s": args.load_after, "load_timeout_s": args.load_timeout}
    rep = run(args.out, args.faults.split(","), args.repeats, policy, options)
    print((args.out / "report.md").read_text())
    return 0 if all(r["recovered"] == r["repeats"] for r in rep.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
