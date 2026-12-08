"""Serve the collector's latest reading in the Prometheus text format, as `gpubench_<signal>`.

These are the names the translated alert rules use (observability/to_prometheus.py), so a
Prometheus that scrapes this port evaluates the same rules on the same readings as rules.py.
Every sample carries the time of the reading. A signal that could not be read is left out, which
Prometheus takes as "gone" (with `track_timestamps_staleness`), as rules.py does. Listens on
localhost only.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from . import rules
from .to_prometheus import PREFIX, number

SKIP = {"t", "tick_s", "procs"}


def render(row: dict | None) -> str:
    """One reading of the collector as text. Histograms become `_bucket`, `_sum` and `_count`."""
    if not row:
        return ""
    row = rules.derive([row])[0]
    stamp = int(round(row["t"] * 1000))
    lines = []
    for key in sorted(set(row) - SKIP):
        value, name = row[key], PREFIX + key
        if isinstance(value, dict) and "cum" in value:
            lines.append(f"# TYPE {name} histogram")
            for bound, cum in zip(value["le"], value["cum"]):
                le = "+Inf" if bound == float("inf") else number(bound)
                lines.append(f'{name}_bucket{{le="{le}"}} {number(cum)} {stamp}')
            lines += [f"{name}_sum {float(value['sum'])!r} {stamp}", f"{name}_count {number(value['count'])} {stamp}"]
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            lines += [f"# TYPE {name} {'counter' if key.endswith('_total') else 'gauge'}", f"{name} {float(value)!r} {stamp}"]
    return "\n".join(lines) + "\n"


def serve(latest: Callable[[], dict | None], port: int) -> ThreadingHTTPServer:
    """An HTTP server (not yet started: call serve_forever in a thread) that answers /metrics."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802  (the name http.server calls)
            if self.path.split("?")[0] != "/metrics":
                self.send_error(404)
                return
            body = render(latest()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
