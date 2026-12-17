#!/bin/bash
# One-time preparation of the compression measurement on a login node, after setup.sh. Safe to re-run.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage
#   cd $GPUBENCH_ROOT/src && cluster/slurm/setup_compress.sh
#
# Downloads the two compressed models of configs/models_compress.yaml (14.4 GB, pinned commits; the
# 16-bit one is there already), checks their sizes, says whether their tokenizer files differ from the
# 16-bit model's, and puts the serving environment into one archive for the jobs (job_compress.sbatch).
set -uo pipefail
: "${GPUBENCH_ROOT:?directory on shared storage; this checkout must be \$GPUBENCH_ROOT/src}"
P=$GPUBENCH_ROOT
SRC=$(cd "$(dirname "$0")/../.." && pwd)
[ "$SRC" -ef "$P/src" ] || { echo "run this from the checkout at $P/src"; exit 1; }
[ -x "$P/venv/bin/python" ] || { echo "run cluster/slurm/setup.sh first (it makes the environment)"; exit 1; }
export HF_HOME=$P/hf HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
step() { echo "== $(date -u +%FT%TZ) $*"; }

step "models"
cd "$SRC" && "$P/venv/bin/python" - <<'PY' || { echo "FAILED models"; exit 1; }
import filecmp
import time
from pathlib import Path

import yaml
from gpubench.runner import download_model

specs = yaml.safe_load(open("configs/models_compress.yaml"))["models"]
paths = {}
for name, spec in specs.items():
    t = time.time()
    paths[name] = Path(download_model(spec)[0])
    gb = sum(f.stat().st_size for f in paths[name].glob("*.safetensors")) / 1e9
    print(f"{name}: {gb:.2f} GB of weights, {time.time() - t:.0f} s", flush=True)
    assert abs(gb - spec["download_gb"]) < 0.02, f"{name}: expected {spec['download_gb']} GB"
base = paths.pop("qwen2.5-7b")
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
