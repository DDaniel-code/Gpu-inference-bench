"""Start, wait for and stop the inference server of one stage (vLLM, Transformers baseline or stub)."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import gpumon


class Stuck(RuntimeError):
    """Nothing came back in the time that was allowed. Trying the next thing would most likely wait as long again."""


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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, engine: str, model_name: str, model_path: str | None, plan: dict,
                 log_path: Path, port: int | None = None):
        self.engine, self.model_name, self.model_path = engine, model_name, model_path
        # A port that is free now, not a fixed one: on a shared machine another user's server may
        # already listen on any well-known port, and it would answer our requests.
        self.plan, self.log_path, self.port = plan, log_path, port or free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def command(self) -> list[str]:
        py = sys.executable
        if self.engine == "vllm":
            # The script is given to this Python instead of being started by its first line: that line names
            # the environment it was installed in, not the copy a job unpacked onto the node's own disk.
            return [py, str(Path(py).parent / "vllm"), "serve", str(self.model_path),
                    "--served-model-name", self.model_name, "--host", "127.0.0.1",
                    "--port", str(self.port), f"--max-model-len={self.plan['max_model_len']}",
                    *self.plan.get("vllm_args", [])]
        if self.engine == "hf":
            hf = self.plan.get("hf", {})
            return [py, "-m", "gpubench.hf_server", "--model", str(self.model_path), "--name", self.model_name,
                    "--port", str(self.port), "--dtype", hf.get("dtype", "bfloat16"),
                    "--max-wait-ms", str(hf.get("max_wait_ms", 100))]
        if self.engine == "stub":
            return [py, "-m", "gpubench.stub_server", "--name", self.model_name, "--port", str(self.port),
                    *self.plan.get("stub_args", [])]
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
                if not self.is_ours():
                    listed = json.dumps(http_json(f"{self.base_url}/v1/models"))[:300]
                    self.stop()
                    raise RuntimeError(f"port {self.port} is answered by a server that does not serve "
                                       f"{self.model_name}, so not the one started here; it lists {listed}")
                self.startup_s = time.time() - t0
                return
            time.sleep(1.0 if self.engine != "stub" else 0.1)
        self.stop()
        raise Stuck(f"server not ready after {timeout_s:.0f}s: {self.log_tail()}")

    def is_ours(self) -> bool:
        """The server that answers serves our model name (all three engines list it at /v1/models)."""
        listed = http_json(f"{self.base_url}/v1/models", timeout=10) or {}
        return self.model_name in [m.get("id") for m in listed.get("data", []) if isinstance(m, dict)]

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
