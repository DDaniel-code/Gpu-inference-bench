"""Background GPU sampler built on `nvidia-smi`.

A thread runs `nvidia-smi --query-gpu=...` every `interval` seconds and keeps (time, utilisation %,
memory used MiB, power W, temperature C). `window(t0, t1)` summarises the samples that fall inside one
benchmark repeat. Set GPUBENCH_NVIDIA_SMI to point at another executable (the tests use a fake one).
"""
from __future__ import annotations

import csv
import gzip
import os
import subprocess
import threading
import time
from pathlib import Path

QUERY = "utilization.gpu,memory.used,power.draw,temperature.gpu"


def smi_path() -> str:
    return os.environ.get("GPUBENCH_NVIDIA_SMI", "nvidia-smi")


def query_once(fields: str = QUERY) -> list[str] | None:
    try:
        out = subprocess.run(
            [smi_path(), f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


class GpuMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[tuple[float, float | None, float | None, float | None, float | None]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> "GpuMonitor":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = time.time()
            row = query_once()
            if row and len(row) >= 4:
                with self._lock:
                    self.samples.append((t, *(_num(x) for x in row[:4])))
            self._stop.wait(max(0.0, self.interval - (time.time() - t)))

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)

    def window(self, t0: float, t1: float) -> dict:
        with self._lock:
            rows = [s for s in self.samples if t0 <= s[0] <= t1]
        util = [s[1] for s in rows if s[1] is not None]
        mem = [s[2] for s in rows if s[2] is not None]
        power = [s[3] for s in rows if s[3] is not None]
        return {
            "gpu_samples": len(rows),
            "gpu_util_mean": round(sum(util) / len(util), 1) if util else None,
            "gpu_util_max": max(util) if util else None,
            "vram_peak_mib": max(mem) if mem else None,
            "power_mean_w": round(sum(power) / len(power), 1) if power else None,
        }

    def dump(self, path: Path) -> None:
        with self._lock:
            rows = list(self.samples)
        with gzip.open(path, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unix_time", "util_pct", "mem_used_mib", "power_w", "temp_c"])
            for r in rows:
                w.writerow([f"{r[0]:.3f}", *("" if x is None else x for x in r[1:])])
