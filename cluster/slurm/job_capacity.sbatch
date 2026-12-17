#!/bin/bash
# One sweep for capacity/ on a Slurm cluster: one GPU, one real vLLM server, open-loop load at rising
# rates until the promise in capacity/promise.yaml has broken at two rates in a row. Account,
# partition and time limit come from the command line, e.g.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ venv/ hf/ runs/
#   export RATES=4,8,10,12,14,16,20,24                 # not inside --export: its list is split at commas and the job would get RATES=4
#   sbatch --account=<account> --partition=<gpu partition> --time=01:15:00 \
#          --export=ALL,GPUBENCH_ROOT,RATES,GPU=a40,RUN=capacity-YYYYMMDD cluster/slurm/job_capacity.sbatch
#
# RATES are requests a second and must rise; choose them around the card's peak-throughput rate
# (python -m capacity.plan has peak_rate, from results/summary/cells.csv), some below and some above.
# Each rate is SECONDS of arrivals (default 120) and then waits for its last answers, so a sweep of
# eight rates takes about 25 minutes after the server has started.
# The server may take START_TIMEOUT seconds (default 1800) to answer its first request; the time
# limit has to cover that and the sweep.
# Run on an A40 on 2026-12-16 (results/capacity/a40/): 17 minutes, 307 s of them for the start;
# on an A100 on 2026-12-17 (results/capacity/a100/, rates 18 to 41): 17 minutes, 282 s for the start. An
# attempt on 2026-12-14 allowed the server 900 s, which was not enough that day: its Python libraries
# took about ten minutes to load from the shared file system.
#SBATCH --job-name=gpubench-cap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=1
set -uo pipefail
: "${GPUBENCH_ROOT:?directory with src/ venv/ hf/ runs/}" "${GPU:?label for the results, e.g. a40}" "${RUN:?run name}" "${RATES:?rising rates, e.g. 4,8,12,16}"
MODEL=${MODEL:-qwen2.5-7b}
SECONDS_PER_RATE=${SECONDS_PER_RATE:-120}
START_TIMEOUT=${START_TIMEOUT:-1800}
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
mkdir -p "$OUT"

export HF_HOME=$GPUBENCH_ROOT/hf HF_HUB_OFFLINE=1          # the model was downloaded beforehand
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=$GPUBENCH_ROOT/venv/bin/python
ulimit -n 8192 2>/dev/null || echo "open files: limit stays at $(ulimit -n)"     # one connection per open request, on both sides

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ) rates: $RATES, $SECONDS_PER_RATE s each"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$GPUBENCH_ROOT/src" || exit 1
cat VERSION 2>/dev/null
MODEL_PATH=$("$PY" -c "import yaml; from gpubench.runner import download_model; print(download_model(yaml.safe_load(open('configs/models.yaml'))['models']['$MODEL'])[0])") || exit 1

"$PY" -m capacity.sweep --out "$OUT/sweep-short" --engine vllm --model "$MODEL" --model-path "$MODEL_PATH" --plan configs/plan_full.yaml \
  --rates "$RATES" --seconds "$SECONDS_PER_RATE" --prompt short --output-tokens 128 \
  --request-timeout 60 --start-timeout "$START_TIMEOUT" --pause 10 --stop-after 2 --max-in-flight 2048
echo "== exit code $? $(date -u +%FT%TZ)"
# the card after the sweep: memory given back, and any error the driver counted
nvidia-smi --query-gpu=memory.used,ecc.errors.uncorrected.volatile.total,temperature.gpu --format=csv,noheader
echo "== end $(date -u +%FT%TZ)"
