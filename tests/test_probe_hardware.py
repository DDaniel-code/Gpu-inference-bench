"""cluster/slurm/probe_hardware.sh must never fail a job, with or without a GPU on the machine."""
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "cluster" / "slurm" / "probe_hardware.sh"


def run(out: Path, path: str) -> str:
    done = subprocess.run(["/bin/bash", str(SCRIPT), str(out)], env={**os.environ, "PATH": path},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return (out / "hardware.txt").read_text()


def test_without_a_gpu_it_says_so_and_still_ends_well(tmp_path):
    text = run(tmp_path / "out", "/usr/bin:/bin")
    assert "nvidia-smi: not on the PATH" in text
    for head in ("== GPU, from the kernel's files", "== the board and its firmware", "== the kernel's log", "== other sources"):
        assert head in text


def test_fields_are_asked_one_at_a_time_and_serial_numbers_are_not_printed(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    fake = tools / "nvidia-smi"
    # knows two fields and fails on every other one, like a driver that lacks a field
    fake.write_text("""#!/bin/sh
case "$*" in
  *--query-gpu=vbios_version*) echo "94.02.5C.00.04" ;;
  *--query-gpu=pcie.link.gen.current*) echo "4" ;;
  *--query-gpu=pci.bus_id*) echo "00000000:C1:00.0" ;;
  -q) echo "full report" ;;
  *) echo "Field is not a valid field to query."; exit 2 ;;
esac
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    text = run(tmp_path / "out", f"{tools}:/usr/bin:/bin")
    assert "   vbios_version: 94.02.5C.00.04" in text
    assert "   pcie.link.gen.current: 4" in text
    assert "   power.limit: Field is not a valid field to query." in text      # one unknown field costs only itself
    assert (tmp_path / "out" / "nvidia-smi-q.txt").read_text().strip() == "full report"
    assert "bus id '0000:c1:00.0'" in text or "/sys/bus/pci/devices/0000:c1:00.0/" in text   # written the way /sys writes it


def test_an_error_text_is_not_taken_for_a_bus_id(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    fake = tools / "nvidia-smi"
    fake.write_text("#!/bin/sh\necho 'NVIDIA-SMI has failed because it could not communicate with the driver.'\nexit 9\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    assert "no PCI directory for the card (bus id '')" in run(tmp_path / "out", f"{tools}:/usr/bin:/bin")


def test_serial_numbers_are_only_tested_for_readability():
    lines = [l for l in SCRIPT.read_text().splitlines() if "serial" in l or "uuid" in l]
    code = [l for l in lines if not l.lstrip().startswith("#")]
    assert code and all("readable " in l and "value " not in l for l in code), code


def test_the_reliability_job_runs_the_probe_before_anything_that_needs_the_model():
    """The job of 2026-12-10 described the probe in its header and never called it."""
    job = (SCRIPT.parent / "job_reliability.sbatch").read_text()
    code = [l for l in job.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    calls = [i for i, l in enumerate(code) if "probe_hardware.sh" in l]
    assert len(calls) == 1 and '"$OUT/hardware"' in code[calls[0]]
    assert calls[0] < next(i for i, l in enumerate(code) if l.startswith("MODEL_PATH="))
    assert any('"$STEPS" = hardware' in l and "exit 0" in l for l in code)      # a job that only looks at the hardware
