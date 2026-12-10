#!/bin/bash
# One fine-tuning measurement job on a Slurm cluster: one GPU, 4 CPUs, the plan in
# configs/plan_finetune.yaml. It uses its own environment ($GPUBENCH_ROOT/venv-train, made by
# setup_finetune.sh) and leaves the serving environment alone.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ venv-train/ hf/ runs/
#   sbatch --account=<account> --partition=<gpu partition> --time=01:00:00 \
#          --export=ALL,GPU=a100,RUN=finetune-YYYYMMDD cluster/slurm/job_finetune.sbatch
#
# A stage (one method) that finished is not run again, so a job that was cut off can simply be
# submitted again with the same RUN.
#
# The job does not read the environment from shared storage file by file. It unpacks one archive
# ($GPUBENCH_ROOT/packs/venv-train.tar, made by setup_finetune.sh) onto the node's own disk and runs
# from there. Every step prints how far into the job it started, and has a time limit: if the node
# cannot read its files in that time the job stops with code 3 instead of waiting out its time limit.
#   SETUP_LIMIT  seconds for unpacking, and again for the first import (default 600)
#   READ_LIMIT   seconds for reading the weight files once (default 600)
#   STALL_LIMIT  seconds without progress after which the run writes where it stands and ends (default 900)
#   LOCAL_DISK   a directory on the node's own disk (default /tmp)
#SBATCH --job-name=gpubench-ft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gpus=1
set -euo pipefail
: "${GPUBENCH_ROOT:?directory with src/ venv-train/ hf/ runs/}" "${GPU:?label for the results, e.g. a100}" "${RUN:?run name}"
PLAN=${PLAN:-finetune}
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
mkdir -p "$OUT"

export HF_HOME=$GPUBENCH_ROOT/hf HF_HUB_OFFLINE=1          # the model was downloaded by setup.sh
export DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

stamp() { echo "== +$((SECONDS / 60))m$(printf %02d $((SECONDS % 60)))s $*"; }
stop() { stamp "STOPPED: $*"; exit 3; }
SETUP_LIMIT=${SETUP_LIMIT:-600} READ_LIMIT=${READ_LIMIT:-600} STALL_LIMIT=${STALL_LIMIT:-900}

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$GPUBENCH_ROOT/src"
cat VERSION 2>/dev/null || true

stamp "environment: unpack onto the node's own disk"
LOCAL=${LOCAL_DISK:-/tmp}/gpubench-${SLURM_JOB_ID:-$$}
trap 'rm -rf "$LOCAL"' EXIT
rc=0
ENV_DIR=$(bash cluster/slurm/local_env.sh "${PACK_FILE:-$GPUBENCH_ROOT/packs/venv-train.tar}" "$LOCAL" "$SETUP_LIMIT") || rc=$?
if [ $rc -eq 3 ]; then stop "the environment archive could not be read in $SETUP_LIMIT s"; fi
if [ $rc -ne 0 ]; then ENV_DIR=$GPUBENCH_ROOT/venv-train; stamp "environment: not unpacked, using the one on shared storage"; fi
PY=$ENV_DIR/bin/python

stamp "environment: first import"
rc=0
timeout "$SETUP_LIMIT" "$PY" -c "import torch, transformers, peft, bitsandbytes; assert torch.cuda.is_available(); print('check ok:', torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__, torch.cuda.get_device_name(0))" || rc=$?
if [ $rc -eq 124 ]; then stop "the libraries were not imported in $SETUP_LIMIT s"; fi
[ $rc -eq 0 ] || exit $rc
timeout 120 "$PY" -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || true

stamp "measurement"
"$PY" -m gpubench.finetune --plan "configs/plan_$PLAN.yaml" --gpu "$GPU" --out "$OUT" \
      --read-limit "$READ_LIMIT" --stall-limit "$STALL_LIMIT"
stamp "end $(date -u +%FT%TZ)"
