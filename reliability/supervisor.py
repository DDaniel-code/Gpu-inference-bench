"""Watch one server with real requests, restart it when it fails, and say when it works again.

Every `interval_s` the supervisor sends a small chat request (a probe). The server counts as failed
when its process has exited, or when `fail_after` probes in a row were refused, timed out, answered
with an error, or took longer than `slow_s`. The action is always the same: kill the server's
processes and start it again, up to `max_restarts` times.

A restarted process is not a recovered service. The incident is closed only after `verify_requests`
probes in a row were answered correctly by the new server. Until then it stays open, and if the
restarts are used up it is recorded as not recovered.

Everything is written to a list of events with times, from which the drills compute how long
detection and recovery took.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from gpubench.servers import Server


@dataclass
class Policy:
    interval_s: float = 1.0
    probe_timeout_s: float = 5.0
    fail_after: int = 2             # failed probes in a row before the server counts as failed
    slow_s: float | None = None     # a probe that takes longer than this is a failed probe
    verify_requests: int = 3        # good probes in a row that close an incident
    start_timeout_s: float = 600.0
    max_restarts: int = 3
    backoff_s: float = 2.0          # pause after a restart that failed


@dataclass
class Incident:
    first_failure_at: float
    detected_at: float
    reason: str
    restarts: list[dict] = field(default_factory=list)
    recovered_at: float | None = None
    verified_requests: int = 0
    gave_up_at: float | None = None

    @property
    def open(self) -> bool:
        return self.recovered_at is None and self.gave_up_at is None


def probe(base_url: str, model: str, timeout_s: float) -> tuple[bool, float, str | None]:
    """One real request: a chat completion of one token. Returns (ok, seconds, reason if not ok)."""
    payload = {"model": model, "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
               "max_tokens": 1, "temperature": 0.0, "stream": False}
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read())
        message = body["choices"][0]["message"]
        if not (message.get("content") or message.get("reasoning_content")) or not body.get("usage", {}).get("completion_tokens"):
            return False, time.perf_counter() - t0, "empty answer"
        return True, time.perf_counter() - t0, None
    except urllib.error.HTTPError as exc:
        return False, time.perf_counter() - t0, f"HTTP {exc.code}"
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        text = str(getattr(exc, "reason", exc))
        return False, time.perf_counter() - t0, "timeout" if "timed out" in text else "refused"
    except (KeyError, IndexError, json.JSONDecodeError):
        return False, time.perf_counter() - t0, "malformed answer"


def force_stop(server: Server) -> None:
    """Kill the server's processes without asking: a stopped or wedged process does not react to SIGTERM."""
    if server.proc is not None and server.proc.poll() is None:
        try:
            os.killpg(server.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            server.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    server.stop()        # for GPU servers this also waits until the GPU's memory is free again


class Supervisor:
    def __init__(self, server: Server, policy: Policy | None = None, log_dir: Path | None = None):
        self.server, self.policy = server, policy or Policy()
        self.log_dir = Path(log_dir) if log_dir else server.log_path.parent
        self.events: list[dict] = []
        self.incidents: list[Incident] = []
        self.probes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._starts = 0

    def note(self, kind: str, **more) -> None:
        self.events.append({"t": round(time.time(), 3), "kind": kind, **more})

    def current(self) -> Incident | None:
        return self.incidents[-1] if self.incidents and self.incidents[-1].open else None

    def _restart(self, incident: Incident) -> bool:
        started = time.time()
        self.note("restart_started", attempt=len(incident.restarts) + 1)
        force_stop(self.server)
        self._starts += 1
        self.server.log_path = self.log_dir / f"server-restart-{self._starts}.log"
        try:
            self.server.start(timeout_s=self.policy.start_timeout_s)
            ok, error = True, None
        except RuntimeError as exc:
            ok, error = False, str(exc)[:300]
            force_stop(self.server)
        incident.restarts.append({"started_at": round(started, 3), "seconds": round(time.time() - started, 3), "ok": ok, "error": error})
        self.note("restart_ok" if ok else "restart_failed", error=error)
        return ok

    def run(self) -> None:
        p = self.policy
        failures, first_failure, good = 0, None, 0
        while not self._stop.is_set():
            tick = time.time()
            incident = self.current()
            exited = not self.server.alive()
            ok, seconds, reason = (False, 0.0, "process exited") if exited else probe(self.server.base_url, self.server.model_name, p.probe_timeout_s)
            self.probes += 1
            if ok and p.slow_s is not None and seconds > p.slow_s:
                ok, reason = False, f"slow ({seconds:.1f} s)"
            now = time.time()
            if ok:
                failures, first_failure = 0, None
                if incident is not None:
                    good += 1
                    if good >= p.verify_requests:
                        incident.recovered_at, incident.verified_requests = now, good
                        self.note("recovered", verified_requests=good)
            else:
                good = 0
                failures += 1
                first_failure = first_failure or tick
                self.note("probe_failed", reason=reason, seconds=round(seconds, 3))
                if incident is None and (exited or failures >= p.fail_after):
                    incident = Incident(first_failure_at=first_failure, detected_at=now, reason=reason)
                    self.incidents.append(incident)
                    self.note("detected", reason=reason)
                if incident is not None and (exited or failures >= p.fail_after):
                    if len(incident.restarts) >= p.max_restarts:
                        incident.gave_up_at = now
                        self.note("gave_up", restarts=len(incident.restarts))
                        return                        # restarting did not help: this needs a person
                    elif self._restart(incident):
                        failures, first_failure = 0, None
                        continue                      # probe the new server at once
                    else:
                        self._stop.wait(p.backoff_s)
                        continue
            self._stop.wait(max(0.0, p.interval_s - (time.time() - tick)))

    def start(self) -> "Supervisor":
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.policy.start_timeout_s + self.policy.probe_timeout_s + 30)
