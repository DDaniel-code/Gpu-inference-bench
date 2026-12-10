#!/bin/bash
# One-time setup of the fine-tuning environment on a login node, after setup.sh (which makes the
# uv bootstrap and downloads the models). Safe to re-run.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage
#   cd $GPUBENCH_ROOT/src && cluster/slurm/setup_finetune.sh
#
# The environment is separate from the serving one ($GPUBENCH_ROOT/venv is not touched): the same
# package versions as the serving runs (results/raw/l4/pip_freeze.txt, so torch and transformers are
# identical) plus the two fine-tuning libraries in the versions the tests were run with.
set -uo pipefail
: "${GPUBENCH_ROOT:?directory on shared storage; this checkout must be \$GPUBENCH_ROOT/src}"
P=$GPUBENCH_ROOT
SRC=$(cd "$(dirname "$0")/../.." && pwd)
[ "$SRC" -ef "$P/src" ] || { echo "run this from the checkout at $P/src"; exit 1; }
[ -x "$P/uvboot/bin/uv" ] || { echo "run cluster/slurm/setup.sh first (it installs uv)"; exit 1; }
export UV_CACHE_DIR=${UV_CACHE_DIR:-$P/uvcache}
PEFT=0.22.0 BITSANDBYTES=0.50.2
step() { echo "== $(date -u +%FT%TZ) $*"; }

if [ ! -x "$P/venv-train/bin/python" ] || ! "$P/venv-train/bin/python" -c "import peft, bitsandbytes" 2>/dev/null; then
  step "venv-train (standalone Python 3.12)"
  "$P/uvboot/bin/uv" venv -q --clear --python 3.12 --python-preference only-managed --seed "$P/venv-train" || { echo "FAILED venv"; exit 1; }
  step "packages"
  grep -vE "^(flashinfer-jit-cache|flashinfer-cubin|gpu-inference-bench|-e )" "$SRC/results/raw/l4/pip_freeze.txt" > "$P/requirements-train.lock"
  printf 'peft==%s\nbitsandbytes==%s\n' "$PEFT" "$BITSANDBYTES" >> "$P/requirements-train.lock"
  "$P/uvboot/bin/uv" pip install -q --python "$P/venv-train/bin/python" -r "$P/requirements-train.lock" \
     --extra-index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://download.pytorch.org/whl/cpu \
     --index-strategy unsafe-best-match || { echo "FAILED package install"; exit 1; }
fi
"$P/venv-train/bin/python" -c "import torch, transformers, peft, bitsandbytes; print('import ok:', torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__, 'cuda build', torch.version.cuda)" \
  || { echo "FAILED import"; exit 1; }
# one archive of the environment, for jobs to unpack onto the node's own disk (see job_finetune.sbatch)
PACK=$P/packs/venv-train.tar
if [ ! -f "$PACK" ] || [ "$P/venv-train/pyvenv.cfg" -nt "$PACK" ]; then
  step "archive of the environment"
  bash "$SRC/cluster/slurm/pack_env.sh" "$P/venv-train" "$PACK" || { echo "FAILED archive"; exit 1; }
fi
step "setup done"
