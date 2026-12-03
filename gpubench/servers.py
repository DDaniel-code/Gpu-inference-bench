"""Start, wait for and stop the inference server of one stage (vLLM, Transformers baseline or stub)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import gpumon


def http_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict | None:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return json.loads(body) if body.strip() else {}
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return None


class Server:
    def __init__(self, engine: str, model_name: str, model_path: str | None, plan: dict,
                 log_path: Path, port: int = 8000):
        self.engine, self.model_name, self.model_path = engine, model_name, model_path
        self.plan, self.log_path, self.port = plan, log_path, port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def command(self) -> list[str]:
        py = sys.executable
        if self.engine == "vllm":
            return [str(Path(py).parent / "vllm"), "serve", str(self.model_path),
                    "--served-model-name", self.model_name, "--host", "127.0.0.1",
                    "--port", str(self.port), f"--max-model-len={self.plan['max_model_len']}",
                    *self.plan.get("vllm_args", [])]
        if self.engine == "hf":
            hf = self.plan.get("hf", {})
            return [py, "-m", "gpubench.hf_server", "--model", str(self.model_path), "--name", self.model_name,
                    "--port", str(self.port), "--dtype", hf.get("dtype", "bfloat16"),
                    "--max-wait-ms", str(hf.get("max_wait_ms", 100))]
        if self.engine == "stub":
            return [py, "-m", "gpubench.stub_server", "--port", str(self.port), *self.plan.get("stub_args", [])]
        raise ValueError(f"unknown engine {self.engine}")

    def start(self, timeout_s: float = 1500.0) -> None:
        log = open(self.log_path, "w")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        t0 = time.time()
        self.proc = subprocess.Popen(self.command(), stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env,
                                     cwd=str(Path(__file__).resolve().parent.parent))
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with code {self.proc.returncode}: {self.log_tail()}")
            if http_json(f"{self.base_url}/health", timeout=3) is not None:
                self.startup_s = time.time() - t0
                return
            time.sleep(1.0 if self.engine != "stub" else 0.1)
        self.stop()
        raise RuntimeError(f"server not ready after {timeout_s:.0f}s: {self.log_tail()}")

    def log_tail(self, n: int = 15) -> str:
        try:
            return " | ".join(self.log_path.read_text(errors="replace").splitlines()[-n:])[-2000:]
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def configure(self, **kw) -> dict | None:
        """Baseline only: set the batch size for the next cell."""
        return http_json(f"{self.base_url}/config", kw) if self.engine != "vllm" else None

    def stats(self, reset: bool = False) -> dict | None:
        if self.engine == "vllm":
            return None
        if reset:
            return http_json(f"{self.base_url}/stats/reset", {})
        return http_json(f"{self.base_url}/stats")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=30)
        self.proc = None
        if self.engine in ("vllm", "hf"):
            # Do not start the next server before this one has given its GPU memory back.
            for _ in range(60):
                row = gpumon.query_once("memory.used")
                if not row or float(row[0]) < 1000:
                    break
                time.sleep(2)
