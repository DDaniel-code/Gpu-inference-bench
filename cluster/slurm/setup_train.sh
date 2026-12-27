#!/bin/bash
# One-time preparation of the train-from-scratch module on a login node, after setup_finetune.sh
# (whose environment the jobs use). Safe to re-run.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage
#   cd $GPUBENCH_ROOT/src && cluster/slurm/setup_train.sh
#
# Downloads the two text files that configs/plan_train.yaml names, at the pinned revision of the
# dataset, into $GPUBENCH_ROOT/data/train/text (1.94 GB; no login is needed). It first says how much
# room is left, and checks the size of every file against the plan afterwards. Nothing else of the
# dataset is fetched, and no package is installed.
set -uo pipefail
: "${GPUBENCH_ROOT:?directory on shared storage; this checkout must be \$GPUBENCH_ROOT/src}"
P=$GPUBENCH_ROOT
PLAN=${PLAN:-train}
SRC=$(cd "$(dirname "$0")/../.." && pwd)
[ "$SRC" -ef "$P/src" ] || { echo "run this from the checkout at $P/src"; exit 1; }
[ -x "$P/venv-train/bin/python" ] || { echo "run cluster/slurm/setup_finetune.sh first (it makes the environment)"; exit 1; }
[ -f "$P/packs/venv-train.tar" ] || { echo "no archive of the environment: run cluster/slurm/setup_finetune.sh"; exit 1; }
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
step() { echo "== $(date -u +%FT%TZ) $*"; }

step "text of plan $PLAN"
mkdir -p "$P/data/$PLAN/text"
cd "$SRC" && "$P/venv-train/bin/python" - "configs/plan_$PLAN.yaml" "$P/data/$PLAN/text" <<'PY' || { echo "FAILED text"; exit 1; }
import shutil
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

data, dest = yaml.safe_load(open(sys.argv[1]))["data"], Path(sys.argv[2])
files = list(data["files"].values())
missing = [f for f in files if not (dest / f["name"]).is_file() or (dest / f["name"]).stat().st_size != f["bytes"]]
new_gb = sum(f["bytes"] for f in missing) / 1e9
free_gb = shutil.disk_usage(dest).free / 1e9
print(f"{data['repo']} at {data['revision'][:12]}, licence {data['licence']}: {len(missing)} of {len(files)} files to download, "
      f"{new_gb:.2f} GB; free on that storage: {free_gb:.0f} GB", flush=True)
assert free_gb > new_gb + 50, "less than 50 GB would be left: not downloading"
for f in missing:
    t = time.time()
    hf_hub_download(data["repo"], f["name"], repo_type="dataset", revision=data["revision"], local_dir=dest)
    print(f"{f['name']}: {(dest / f['name']).stat().st_size:,} bytes, {time.time() - t:.0f} s", flush=True)
for f in files:
    size = (dest / f["name"]).stat().st_size
    assert size == f["bytes"], f"{f['name']} has {size:,} bytes, the plan names {f['bytes']:,}"
print("both files are there, with the sizes the plan names")
PY
step "setup done"
