import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["GPUBENCH_NVIDIA_SMI"] = str(ROOT / "tests" / "fake_nvidia_smi.sh")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        assert proc.poll() is None, "server exited"
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("server did not start")


@pytest.fixture
def stub():
    """Start a stub server with known timings; yields a function (args) -> base_url."""
    procs = []

    def start(*args: str) -> str:
        port = free_port()
        proc = subprocess.Popen([sys.executable, "-m", "gpubench.stub_server", "--port", str(port), *args],
                                cwd=ROOT)
        procs.append(proc)
        wait_health(port, proc)
        return f"http://127.0.0.1:{port}"

    yield start
    for p in procs:
        p.terminate()
        p.wait(timeout=10)
