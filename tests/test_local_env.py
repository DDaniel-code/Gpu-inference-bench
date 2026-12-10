"""cluster/slurm/pack_env.sh and local_env.sh: an environment goes into one archive and comes out on
another disk, using the Python that came with it and not the one it was made with."""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parent.parent / "cluster" / "slurm"


def sh(script: str, *args, path: str | None = None):
    env = {**os.environ, "PATH": path} if path else None
    return subprocess.run(["/bin/bash", str(SLURM / script), *map(str, args)], capture_output=True, text=True, timeout=60, env=env)


@pytest.fixture
def packed(tmp_path):
    """A stand-in environment whose bin/python links to a Python outside it, and its archive."""
    base = tmp_path / "shared" / "pythons" / "cpython-9.9-test"
    (base / "bin").mkdir(parents=True)
    exe = base / "bin" / "python9.9"
    exe.write_text("#!/bin/sh\necho stand-in\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (base / "lib").mkdir()
    (base / "lib" / "os.py").write_text("# standard library\n")
    env = tmp_path / "shared" / "venv-x"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").symlink_to(exe)
    (env / "bin" / "python3").symlink_to("python")
    (env / "lib").mkdir()
    (env / "lib" / "package.py").write_text("x = 1\n")
    (env / "pyvenv.cfg").write_text(f"home = {base}/bin\nimplementation = CPython\nversion_info = 9.9\n")
    pack = tmp_path / "shared" / "packs" / "venv-x.tar"
    done = sh("pack_env.sh", env, pack)
    assert done.returncode == 0, done.stderr
    return {"env": env, "base": base, "pack": pack}


def test_the_unpacked_environment_uses_the_unpacked_python(packed, tmp_path):
    local = tmp_path / "node-disk" / "job-1"
    done = sh("local_env.sh", packed["pack"], local, 60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(local / "venv-x")          # nothing but the directory on standard output
    assert "unpacked" in done.stderr
    assert (local / "venv-x" / "lib" / "package.py").read_text() == "x = 1\n"
    assert os.readlink(local / "venv-x" / "bin" / "python") == str(local / "cpython-9.9-test" / "bin" / "python9.9")
    cfg = (local / "venv-x" / "pyvenv.cfg").read_text().splitlines()
    assert f"home = {local}/cpython-9.9-test/bin" in cfg and "version_info = 9.9" in cfg
    assert len([l for l in cfg if l.startswith("home")]) == 1
    assert subprocess.run([str(local / "venv-x" / "bin" / "python3")], capture_output=True, text=True).stdout == "stand-in\n"
    # the environment on shared storage still points where it did
    assert os.readlink(packed["env"] / "bin" / "python") == str(packed["base"] / "bin" / "python9.9")
    assert f"home = {packed['base']}/bin" in (packed["env"] / "pyvenv.cfg").read_text()


def test_without_an_archive_the_caller_is_told_to_use_the_shared_environment(tmp_path):
    done = sh("local_env.sh", tmp_path / "no-such.tar", tmp_path / "local")
    assert done.returncode == 2 and done.stdout == ""


def test_a_broken_archive_leaves_nothing_behind(tmp_path):
    bad = tmp_path / "bad.tar"
    bad.write_bytes(b"this is not an archive" * 100)
    done = sh("local_env.sh", bad, tmp_path / "local")
    assert done.returncode == 2 and done.stdout == ""
    assert not (tmp_path / "local").exists()


@pytest.mark.skipif(shutil.which("timeout") is None, reason="no timeout command on this machine")
def test_storage_that_is_too_slow_stops_the_job_instead_of_falling_back(packed, tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    slow = tools / "tar"
    slow.write_text("#!/bin/sh\nsleep 20\n")           # a read that does not come back
    slow.chmod(slow.stat().st_mode | stat.S_IEXEC)
    done = sh("local_env.sh", packed["pack"], tmp_path / "local", 1, path=f"{tools}:/usr/bin:/bin")
    assert done.returncode == 3 and done.stdout == ""
    assert "not unpacked in 1 s" in done.stderr
    assert not (tmp_path / "local").exists()


def test_an_environment_with_its_own_python_inside_is_refused(tmp_path):
    env = tmp_path / "venv-y"
    (env / "bin").mkdir(parents=True)
    exe = env / "bin" / "python"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (env / "pyvenv.cfg").write_text("home = nowhere\n")
    done = sh("pack_env.sh", env, tmp_path / "y.tar")
    assert done.returncode == 1 and not (tmp_path / "y.tar").exists()


def test_the_job_script_stops_on_slow_storage_and_only_then():
    job = (SLURM / "job_finetune.sbatch").read_text()
    assert 'if [ $rc -eq 3 ]; then stop' in job and 'if [ $rc -eq 124 ]; then stop' in job
    assert "--read-limit" in job and "--stall-limit" in job
    assert "using the one on shared storage" in job               # no archive is not a reason to stop
