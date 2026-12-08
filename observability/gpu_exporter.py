"""Serve the GPU's numbers in the Prometheus text format, read from nvidia-smi.

    python -m observability.gpu_exporter --port 9400

For a Prometheus that scrapes the job from inside (clusters where NVIDIA's DCGM exporter cannot be
run as a normal user). The collector in this directory does not need it: it reads nvidia-smi itself.
Every request runs nvidia-smi once, so the scrape interval is the sampling interval.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpubench import gpumon

METRICS = [("gpubench_gpu_utilization_percent", "GPU utilisation reported by nvidia-smi, 0 to 100"),
           ("gpubench_gpu_memory_used_mib", "GPU memory in use, MiB"),
           ("gpubench_gpu_power_watts", "Power draw of the GPU, W"),
           ("gpubench_gpu_temperature_celsius", "Temperature of the GPU, degrees Celsius")]


def render() -> str:
    got = gpumon.query_once()
    values = [gpumon._num(x) for x in got[:4]] if got and len(got) >= 4 else []
    lines = ["# HELP gpubench_gpu_up 1 if nvidia-smi answered", "# TYPE gpubench_gpu_up gauge", f"gpubench_gpu_up {int(bool(values))}"]
    for (name, text), value in zip(METRICS, values):
        if value is not None:
            lines += [f"# HELP {name} {text}", f"# TYPE {name} gauge", f'{name}{{gpu="0"}} {value}']
    return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802  (the name http.server calls)
        if self.path.split("?")[0] != "/metrics":
            self.send_error(404)
            return
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def serve(port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=9400)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    serve(args.port, args.host).serve_forever()


if __name__ == "__main__":
    main()
