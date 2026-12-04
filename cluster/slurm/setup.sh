#!/bin/bash
# One-time setup on a login node of a Slurm cluster: Python environment and model downloads.
# Run it from a checkout of this repository placed at $GPUBENCH_ROOT/src. Safe to re-run.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage
#   git clone <this repository> $GPUBENCH_ROOT/src && cd $GPUBENCH_ROOT/src && cluster/slurm/setup.sh
#
# The environment gets exactly the package versions recorded on the cloud runs
# (results/raw/l4/pip_freeze.txt), in a standalone Python 3.12 that does not depend on site modules.
# Needs python3 >= 3.9 on the login node to bootstrap uv, and about 60 GB under $GPUBENCH_ROOT
# (hf/ and runs/ may be links to scratch storage, make them before running this).
set -uo pipefail
: "${GPUBENCH_ROOT:?directory on shared storage; this checkout must be \$GPUBENCH_ROOT/src}"
P=$GPUBENCH_ROOT
SRC=$(cd "$(dirname "$0")/../.." && pwd)
[ "$SRC" -ef "$P/src" ] || { echo "run this from the checkout at $P/src"; exit 1; }
mkdir -p "$P/hf" "$P/runs"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$P/uvcache} HF_HOME=$P/hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
step() { echo "== $(date -u +%FT%TZ) $*"; }

if [ ! -x "$P/venv/bin/python" ] || ! "$P/venv/bin/python" -c "import vllm" 2>/dev/null; then
  step "uv bootstrap"
  python3 -m venv "$P/uvboot" && "$P/uvboot/bin/pip" install -q "uv==0.12.5" || { echo "FAILED uv bootstrap"; exit 1; }
  step "venv (standalone Python 3.12)"
  "$P/uvboot/bin/uv" venv -q --clear --python 3.12 --python-preference only-managed --seed "$P/venv" || { echo "FAILED venv"; exit 1; }
  step "packages"
  # The attention-kernel wheels are fetched by the first GPU job (job.sbatch): `vllm download-kernels`
  # needs a GPU to decide which ones.
  grep -vE "^(flashinfer-jit-cache|flashinfer-cubin|gpu-inference-bench|-e )" "$SRC/results/raw/l4/pip_freeze.txt" > "$P/requirements.lock"
  "$P/uvboot/bin/uv" pip install -q --python "$P/venv/bin/python" -r "$P/requirements.lock" \
     --extra-index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://download.pytorch.org/whl/cpu \
     --index-strategy unsafe-best-match || { echo "FAILED package install"; exit 1; }
fi
"$P/venv/bin/python" -c "import torch, vllm, transformers; print('import ok:', torch.__version__, vllm.__version__, transformers.__version__, 'cuda build', torch.version.cuda)" \
  || { echo "FAILED import"; exit 1; }

step "model downloads"
cd "$SRC" && "$P/venv/bin/python" - <<'PY' || { echo "FAILED model download"; exit 1; }
import time
import yaml
from gpubench.runner import download_model
for name, spec in yaml.safe_load(open("configs/models.yaml"))["models"].items():
    t = time.time(); download_model(spec); print(name, "ok", f"{time.time() - t:.0f}s", flush=True)
PY
step "setup done"
