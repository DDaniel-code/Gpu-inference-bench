"""Faults that can be injected into a running server (a gpubench.servers.Server).

  kill            the server's processes are killed outright
  hang            the processes are stopped for a while and then continue by themselves: they stay
                  alive, hold their memory and answer nothing (the stall of
                  incidents/2026-12-04-server-stalls.md, made on purpose)
  errors          a share of the requests fails with HTTP 500
  slow            every first token is delayed
  start-failure   the server is killed and cannot be started again for a while, as when another
                  process holds the GPU's memory: the first restarts fail

kill and hang use signals and work on any server. errors, slow and start-failure use hooks of the
stub server (gpubench/stub_server.py); injecting them into a real server needs a proxy in front of
it or a process that takes GPU memory, which do not exist here yet.
"""
from __future__ import annotations

import os
import signal
import threading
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


class StartFailure(Fault):
    """The server dies and for `hold_s` seconds every start fails. The server has to be started with
    --fail-start-file pointing at `marker`."""
    name, stub_only = "start-failure", True

    def __init__(self, marker: Path, hold_s: float = 5.0):
        self.marker, self.hold_s, self._timer = Path(marker), hold_s, None

    def inject(self, server: Server) -> None:
        self.marker.write_text("held\n")
        self._timer = threading.Timer(self.hold_s, lambda: self.marker.unlink(missing_ok=True))
        self._timer.daemon = True
        self._timer.start()
        signal_group(server, signal.SIGKILL)

    def clear(self, server: Server) -> None:
        if self._timer:
            self._timer.cancel()
        self.marker.unlink(missing_ok=True)
