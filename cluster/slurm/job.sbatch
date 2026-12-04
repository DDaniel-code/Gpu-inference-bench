#!/bin/bash
# One benchmark job on a Slurm cluster: one GPU, the same job shape as the cloud runs (4 CPUs).
# Account, partition and time limit come from the command line or SBATCH_* variables, e.g.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ venv/ hf/ runs/ (see README.md here)
#   sbatch --account=<account> --partition=<gpu partition> --time=04:00:00 \
#          --export=ALL,GPU=a100,RUN=full-YYYYMMDD,PLAN=full cluster/slurm/job.sbatch
#
# A job that is too short for the whole plan runs the stages that fit (the runner is told when the job
# ends and repeats a stage that was cut off); relay.sh resubmits until the plan is complete.
# ONE_STAGE=1 limits a job to one stage.
#SBATCH --job-name=gpubench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
set -euo pipefail
: "${GPUBENCH_ROOT:?directory with src/ venv/ hf/ runs/}" "${GPU:?label for the results, e.g. a100}" "${RUN:?run name}"
PLAN=${PLAN:-full}
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
mkdir -p "$OUT"

export HF_HOME=$GPUBENCH_ROOT/hf HF_HUB_OFFLINE=1          # models are downloaded beforehand (README.md)
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
# the server's live log goes to node-local storage: a write to the shared file system can block for seconds
export GPUBENCH_LIVE_LOG_DIR=$(mktemp -d "${TMPDIR:-/tmp}/gpubench.XXXXXX")
trap 'rm -rf "$GPUBENCH_LIVE_LOG_DIR"' EXIT

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PY=$GPUBENCH_ROOT/venv/bin/python
"$PY" -c "import torch, vllm, transformers; assert torch.cuda.is_available(); print('check ok:', torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
# vLLM's prebuilt attention kernels can only be fetched on a machine with a GPU, so the first job does it.
"$PY" -m pip show -q flashinfer-cubin 2>/dev/null || "$GPUBENCH_ROOT/venv/bin/vllm" download-kernels \
  || echo "warning: download-kernels failed, vLLM will try to compile its kernels at start-up"
"$PY" -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || true

cd "$GPUBENCH_ROOT/src"
"$PY" -m gpubench.runner --plan "configs/plan_$PLAN.yaml" --gpu "$GPU" --out "$OUT" \
  ${SLURM_JOB_END_TIME:+--stop-before "$SLURM_JOB_END_TIME"} ${ONE_STAGE:+--one-stage}
echo "== end $(date -u +%FT%TZ)"
