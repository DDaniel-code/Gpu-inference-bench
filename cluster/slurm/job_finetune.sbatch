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

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PY=$GPUBENCH_ROOT/venv-train/bin/python
"$PY" -c "import torch, transformers, peft, bitsandbytes; assert torch.cuda.is_available(); print('check ok:', torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__, torch.cuda.get_device_name(0))"
"$PY" -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || true

cd "$GPUBENCH_ROOT/src"
"$PY" -m gpubench.finetune --plan "configs/plan_$PLAN.yaml" --gpu "$GPU" --out "$OUT"
echo "== end $(date -u +%FT%TZ)"
