"""Record what a running server, its GPU and its host report, once per interval, into one file.

    python -m observability.collector --server http://127.0.0.1:8011 --out run/series.jsonl \\
        --interval 1 --pid 12345 --probe-dir /path/the/server/writes/to --duration 600

One JSON line per tick. Signals that could not be read are null, so a gap is visible as a gap:

  t                  unix time of the tick
  up, health_s       did /health answer, and how long it took
  scraped            did /metrics answer
  running, waiting, kv_cache, finished_total, prompt_tokens_total, generation_tokens_total
                     gauges and counters of the server (names mapped in observability/metrics.yaml)
  ttft, e2e, queue   histograms of the server: {"le": bounds, "cum": cumulative counts, "sum", "count"}
  gpu_util, gpu_mem_mib, gpu_power_w, gpu_temp_c     from nvidia-smi
  procs              per process of the server (the given pids and their children): state letter as in
                     /proc (R running, S sleeping, D waiting for storage, ...) and CPU seconds used so far
  write_probe_s      how long a small write with fsync took in --probe-dir

The last two exist because of incidents/2026-12-04-server-stalls.md: they are the signals that were
missing to tell a server blocked on storage from one that got no processor time. Process state is
read from /proc, so it is recorded on Linux only.

The host's signals are read first in every tick and the two HTTP requests last, each with a short
timeout, so a server that hangs delays a tick by at most twice --http-timeout and never stops the
GPU and process samples. Ticks that were missed are skipped, not caught up.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from gpubench import gpumon

from . import promtext

METRICS_MAP = Path(__file__).resolve().parent / "metrics.yaml"
GPU_KEYS = ("gpu_util", "gpu_mem_mib", "gpu_power_w", "gpu_temp_c")


def load_map(path: Path = METRICS_MAP) -> dict:
    return yaml.safe_load(path.read_text())["server"]


def server_signals(text: str, metrics_map: dict) -> dict:
    """The collector's signals from one /metrics answer."""
    samples = promtext.parse(text)
    out = {}
    for key, spec in metrics_map.items():
        out[key] = promtext.histogram(samples, spec["metric"]) if spec["kind"] == "histogram" else promtext.total(samples, spec["metric"])
    return out


def http_get(url: str, timeout: float) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status == 200, time.perf_counter() - t0, body
    except (OSError, urllib.error.URLError, ValueError):
        return False, time.perf_counter() - t0, ""


def process_tree(pids: list[int], proc_root: Path) -> list[int]:
    """The given processes and all their descendants (vLLM's engine is a child of its front process)."""
    parent = {}
    for entry in proc_root.glob("[0-9]*"):
        stat = read_stat(int(entry.name), proc_root)
        if stat:
            parent[int(entry.name)] = stat["ppid"]
    found, grew = set(pids), True
    while grew:
        more = {pid for pid, pp in parent.items() if pp in found} - found
        grew = bool(more)
        found |= more
    return sorted(found)


def read_stat(pid: int, proc_root: Path) -> dict | None:
    """State, parent and CPU time of one process from /proc/<pid>/stat. The command name is in
    parentheses and may contain spaces, so the fields are counted from the last ')'."""
    try:
        text = (proc_root / str(pid) / "stat").read_text()
    except OSError:
        return None
    name = text[text.index("(") + 1:text.rindex(")")]
    rest = text[text.rindex(")") + 2:].split()
    ticks = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    return {"name": name, "state": rest[0], "ppid": int(rest[1]), "cpu_s": round((int(rest[11]) + int(rest[12])) / ticks, 2)}


def write_probe(directory: Path) -> float | None:
    """Seconds for a small write that is forced to storage, in the given directory."""
    path = directory / f".write-probe-{os.getpid()}"
    t0 = time.perf_counter()
    try:
        with open(path, "a") as f:
            f.write(f"{time.time():.3f}\n")
            f.flush()
            os.fsync(f.fileno())
        return round(time.perf_counter() - t0, 5)
    except OSError:
        return None


class Collector:
    def __init__(self, server: str | None, out: Path, interval: float = 1.0, pids: list[int] | None = None,
                 probe_dir: Path | None = None, http_timeout: float = 1.0, metrics_map: dict | None = None,
                 proc_root: Path = Path("/proc"), gpu: bool = True, pids_fn=None, export_port: int | None = None):
        self.server, self.out, self.interval = server.rstrip("/") if server else None, Path(out), interval
        self.pids, self.probe_dir, self.http_timeout = pids or [], probe_dir, http_timeout
        self.metrics_map = metrics_map if metrics_map is not None else load_map()
        self.proc_root, self.gpu = Path(proc_root), gpu
        # pids_fn: asked at every tick, for a server that is restarted and gets new process ids
        # export_port: also serve the latest reading for a Prometheus on this machine (export.py)
        self.pids_fn, self.export_port, self.latest, self._exporter = pids_fn, export_port, None, None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> dict:
        row: dict = {"t": round(time.time(), 3)}
        if self.gpu:
            got = gpumon.query_once()
            values = [gpumon._num(x) for x in got[:4]] if got and len(got) >= 4 else [None] * 4
            row.update(dict(zip(GPU_KEYS, values)))
        pids = self.pids_fn() if self.pids_fn else self.pids
        if (pids or self.pids_fn) and self.proc_root.exists():
            row["procs"] = {}
            for pid in process_tree(pids, self.proc_root):
                stat = read_stat(pid, self.proc_root)
                if stat:
                    row["procs"][str(pid)] = {"name": stat["name"], "state": stat["state"], "cpu_s": stat["cpu_s"]}
        if self.probe_dir is not None:
            row["write_probe_s"] = write_probe(self.probe_dir)
        if self.server:
            ok, seconds, _ = http_get(f"{self.server}/health", self.http_timeout)
            row.update(up=int(ok), health_s=round(seconds, 4))
            ok, _, body = http_get(f"{self.server}/metrics", self.http_timeout)
            signals = {key: None for key in self.metrics_map}
            if ok:
                try:
                    signals = server_signals(body, self.metrics_map)
                except ValueError:
                    ok = False
            row.update(scraped=int(ok), **signals)
        row["tick_s"] = round(time.time() - row["t"], 4)
        return row

    def run(self, duration: float | None = None) -> int:
        """Sample until `duration` seconds have passed or stop() is called. Returns the number of ticks."""
        self.out.parent.mkdir(parents=True, exist_ok=True)
        start, ticks = time.time(), 0
        with open(self.out, "a") as f:
            while not self._stop.is_set() and (duration is None or time.time() - start < duration):
                self.latest = self.sample()
                f.write(json.dumps(self.latest) + "\n")
                f.flush()
                ticks += 1
                # the next tick is the next multiple of the interval after now, counted from the start
                due = start + (int((time.time() - start) / self.interval) + 1) * self.interval
                self._stop.wait(max(0.0, due - time.time()))
        return ticks

    def start(self) -> "Collector":
        if self.export_port:
            from . import export
            self._exporter = export.serve(lambda: self.latest, self.export_port)
            threading.Thread(target=self._exporter.serve_forever, daemon=True).start()
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=4 * self.http_timeout + 15)
        if self._exporter:
            self._exporter.shutdown()
            self._exporter.server_close()
        if self.probe_dir is not None:
            (self.probe_dir / f".write-probe-{os.getpid()}").unlink(missing_ok=True)


def read_series(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", help="base URL of the server, e.g. http://127.0.0.1:8011 (omit to record the host only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=None, help="seconds; default: until interrupted")
    ap.add_argument("--pid", type=int, action="append", default=[], help="a server process to watch, with its children")
    ap.add_argument("--probe-dir", type=Path, default=None, help="directory in which to time a small write every tick")
    ap.add_argument("--http-timeout", type=float, default=1.0)
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()
    collector = Collector(args.server, args.out, args.interval, args.pid, args.probe_dir, args.http_timeout, gpu=not args.no_gpu)
    try:
        ticks = collector.run(args.duration)
    except KeyboardInterrupt:
        ticks = len(read_series(args.out))
    collector.stop()
    print(f"{ticks} ticks in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
