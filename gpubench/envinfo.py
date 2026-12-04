"""Collect the hardware and software facts that are stored next to every result."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

from . import gpumon

PACKAGES = ["vllm", "torch", "transformers", "tokenizers", "accelerate", "flashinfer-python",
            "huggingface-hub", "safetensors", "fastapi", "uvicorn", "aiohttp", "numpy"]


def _imds(path: str) -> str | None:
    """EC2 instance metadata (IMDSv2). Returns None anywhere else."""
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
                                     headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except Exception:  # noqa: BLE001 - not on EC2
        return None


def _host() -> dict:
    """Where the run happened when it is not an EC2 instance: a site label given by the job script,
    the Slurm partition, and the CPUs the job may use."""
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"site": os.environ.get("GPUBENCH_SITE") or None,
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION") or None,
            "cpus": cpus, "cpu_model": cpu_model}


def harness_version() -> str | None:
    root = Path(__file__).resolve().parent.parent
    if (root / "VERSION").exists():
        return (root / "VERSION").read_text().strip()
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def collect() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    info = {
        "harness_version": harness_version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "instance_type": _imds("instance-type"),
        "ami_id": _imds("ami-id"),
        "availability_zone": _imds("placement/availability-zone"),
        "host": _host(),
    }
    row = gpumon.query_once("name,driver_version,memory.total,vbios_version")
    if row:
        info["gpu"] = {"name": row[0], "driver_version": row[1], "memory_total_mib": float(row[2]),
                       "vbios_version": row[3] if len(row) > 3 else None}
    try:
        import torch  # only present on the benchmark machine

        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        pass
    return info
