"""Faults that can be injected into a running server (a gpubench.servers.Server).

  kill            the server's processes are killed outright
  hang            the processes are stopped for a while and then continue by themselves: they stay
                  alive, hold their memory and answer nothing (the stall of
                  incidents/2026-12-04-server-stalls.md, made on purpose)
  errors          a share of the requests fails with HTTP 500
  slow            every first token is delayed
  memory-held     the server is killed, and while it is being restarted another process holds the
                  GPU's memory, so the first restarts fail. This is not the server running out of
                  memory while it serves; it is a restart that finds the card taken

kill and hang use signals and work on any server. errors and slow use hooks of the stub server
(gpubench/stub_server.py); injecting them into a real server needs a proxy in front of it, which
does not exist here. memory-held is simulated on the stub (it refuses to start while a marker file
exists); on a real server it starts reliability/gpu_hog.py, which takes the memory of the job's own
card only. That path ran once on a GPU (results/reliability/a40/drills-memory-held/).
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from gpubench.servers import Server, http_json


class Fault:
    name = "fault"
    stub_only = False

    def inject(self, server: Server) -> None:
        raise NotImplementedError

    def clear(self, server: Server) -> None:
        """Undo whatever still lasts. Called when the repeat is over, whether or not the server recovered."""


def signal_group(server: Server, sig: int) -> bool:
    if server.proc is None or server.proc.poll() is not None:
        return False
    try:
        os.killpg(server.proc.pid, sig)
        return True
    except ProcessLookupError:
        return False


class Kill(Fault):
    name = "kill"

    def inject(self, server: Server) -> None:
        signal_group(server, signal.SIGKILL)


class Hang(Fault):
    name = "hang"

    def __init__(self, seconds: float = 30.0):
        self.seconds, self._timer, self._pid = seconds, None, None

    def inject(self, server: Server) -> None:
        self._pid = server.proc.pid
        signal_group(server, signal.SIGSTOP)
        self._timer = threading.Timer(self.seconds, self._resume)
        self._timer.daemon = True
        self._timer.start()

    def _resume(self) -> None:
        try:
            os.killpg(self._pid, signal.SIGCONT)
        except (ProcessLookupError, PermissionError, TypeError):
            pass

    def clear(self, server: Server) -> None:
        if self._timer:
            self._timer.cancel()
        self._resume()


class Errors(Fault):
    name, stub_only = "errors", True

    def __init__(self, share: float = 1.0):
        self.share = share

    def inject(self, server: Server) -> None:
        http_json(f"{server.base_url}/fault", {"error_share": self.share})

    def clear(self, server: Server) -> None:
        http_json(f"{server.base_url}/fault", {}, timeout=2)


class Slow(Fault):
    name, stub_only = "slow", True

    def __init__(self, delay_s: float = 5.0):
        self.delay_s = delay_s

    def inject(self, server: Server) -> None:
        http_json(f"{server.base_url}/fault", {"extra_delay_s": self.delay_s})

    def clear(self, server: Server) -> None:
        http_json(f"{server.base_url}/fault", {}, timeout=2)


class MemoryHeld(Fault):
    """The server dies, and for `hold_s` seconds its restart finds the GPU's memory taken.

    Stub server: it has to be started with --fail-start-file pointing at `marker`, and refuses to
    start while that file exists. Real server: a second process (reliability/gpu_hog.py) is started
    first, waits until the killed server has released the memory, takes it and holds it. That
    process is ended in clear(), ends by itself after `hold_s`, and is ended at interpreter exit, so
    it cannot stay behind however the drill ends."""
    name = "memory-held"

    def __init__(self, marker: Path, hold_s: float = 5.0, arm_timeout_s: float = 300.0, hog_args: list[str] | None = None):
        self.marker, self.hold_s, self.arm_timeout_s = Path(marker), hold_s, arm_timeout_s
        self.hog_args = hog_args or []
        self._timer, self.hog = None, None
        self.state_file = self.marker.with_suffix(".hog-state")

    def hog_state(self) -> str:
        try:
            return self.state_file.read_text().strip()
        except OSError:
            return ""

    def inject(self, server: Server) -> None:
        if server.engine == "stub":
            self.marker.write_text("held\n")
            self._timer = threading.Timer(self.hold_s, lambda: self.marker.unlink(missing_ok=True))
            self._timer.daemon = True
            self._timer.start()
        else:
            self.start_hog()
        signal_group(server, signal.SIGKILL)

    def start_hog(self) -> None:
        """Start the process that will take the memory and wait until it is ready to do so."""
        self.state_file.unlink(missing_ok=True)
        self.hog = subprocess.Popen([sys.executable, "-m", "reliability.gpu_hog", "--hold", str(self.hold_s), "--state-file", str(self.state_file),
                                     "--max-life", str(self.arm_timeout_s + self.hold_s + 60), *self.hog_args],
                                    cwd=str(Path(__file__).resolve().parent.parent))
        atexit.register(self.end_hog)
        t0 = time.time()
        while self.hog_state() not in ("armed", "holding"):
            if self.hog.poll() is not None or time.time() - t0 > self.arm_timeout_s:
                state = self.hog_state()
                self.end_hog()
                raise RuntimeError(f"the process that should hold the GPU's memory did not get ready: {state or 'no state'}")
            time.sleep(0.1)

    def end_hog(self) -> None:
        if self.hog is not None and self.hog.poll() is None:
            self.hog.terminate()
            try:
                self.hog.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.hog.kill()
                self.hog.wait(timeout=10)

    def clear(self, server: Server) -> None:
        if self._timer:
            self._timer.cancel()
        self.marker.unlink(missing_ok=True)
        self.end_hog()
