#!/bin/bash
# One-time preparation of the size measurement on a login node, after setup.sh. Safe to re-run.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage
#   cd $GPUBENCH_ROOT/src && cluster/slurm/setup_size.sh size [size_h200] [size_4bit]
#
# Downloads the models that the named plans need (configs/plan_<name>.yaml, pinned in
# configs/models_size.yaml) and that are not there yet: 33.6 GB for size, another 65.5 GB for
# size_h200, 29.3 GB for size_4bit. It first says how much that is and how much room is left, checks
# every size after the download, says whether a tokenizer file differs from the 7B model's, and puts
# the serving environment into one archive for the jobs (job_size.sbatch) if that is not done yet.
set -uo pipefail
: "${GPUBENCH_ROOT:?directory on shared storage; this checkout must be \$GPUBENCH_ROOT/src}"
[ $# -ge 1 ] || { echo "name the plans: size, size_h200, size_4bit"; exit 1; }
P=$GPUBENCH_ROOT
SRC=$(cd "$(dirname "$0")/../.." && pwd)
[ "$SRC" -ef "$P/src" ] || { echo "run this from the checkout at $P/src"; exit 1; }
[ -x "$P/venv/bin/python" ] || { echo "run cluster/slurm/setup.sh first (it makes the environment)"; exit 1; }
for plan in "$@"; do [ -f "$SRC/configs/plan_$plan.yaml" ] || { echo "no plan named $plan"; exit 1; }; done
export HF_HOME=$P/hf HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
step() { echo "== $(date -u +%FT%TZ) $*"; }

step "models of: $*"
cd "$SRC" && "$P/venv/bin/python" - "$@" <<'PY' || { echo "FAILED models"; exit 1; }
import filecmp
import os
import shutil
import sys
import time
from pathlib import Path

import yaml
from gpubench.runner import download_model

specs = yaml.safe_load(open("configs/models_size.yaml"))["models"]
names = []
for plan in sys.argv[1:]:
    for stage in yaml.safe_load(open(f"configs/plan_{plan}.yaml"))["stages"]:
        if stage["model"] not in names:
            names.append(stage["model"])
hub = Path(os.environ["HF_HOME"]) / "hub"
there = lambda spec: (hub / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]).is_dir()  # noqa: E731
new_gb = sum(specs[n]["download_gb"] for n in names if not there(specs[n]))
free_gb = shutil.disk_usage(hub.resolve()).free / 1e9
print(f"{len(names)} models; to download: {new_gb:.1f} GB; free on that storage: {free_gb:.0f} GB", flush=True)
assert free_gb > new_gb + 50, "less than 50 GB would be left: not downloading"
paths = {}
for name in names:
    spec, t = specs[name], time.time()
    paths[name] = Path(download_model(spec)[0])
    gb = sum(f.stat().st_size for f in paths[name].glob("*.safetensors")) / 1e9
    print(f"{name}: {gb:.2f} GB of weights, {time.time() - t:.0f} s", flush=True)
    assert abs(gb - spec["download_gb"]) < 0.02, f"{name}: expected {spec['download_gb']} GB"
base = Path(download_model(specs["qwen2.5-7b"])[0])          # there since setup.sh: nothing is downloaded
for name, path in paths.items():
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if not filecmp.cmp(base / f, path / f, shallow=False):
            print(f"note: {name} has its own {f}; the report checks that every text gave the same number of tokens")
PY

PACK=$P/packs/venv.tar
if [ ! -f "$PACK" ] || [ "$P/venv/pyvenv.cfg" -nt "$PACK" ]; then
  step "archive of the environment"
  bash "$SRC/cluster/slurm/pack_env.sh" "$P/venv" "$PACK" || { echo "FAILED archive"; exit 1; }
fi
step "setup done"
