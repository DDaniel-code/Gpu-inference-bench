#!/bin/bash
# One job of the train-from-scratch module on a Slurm cluster: one GPU, 4 CPUs, the plan in
# configs/plan_train.yaml (docs/PLAN_TRAIN.md). It uses the fine-tuning environment as it is
# ($GPUBENCH_ROOT/packs/venv-train.tar, made by setup_finetune.sh) and installs nothing.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ packs/ data/ runs/
#   cluster/slurm/setup_train.sh                      # once, on a login node: the two text files
#   sbatch --account=<account> --partition=<gpu partition> --time=00:45:00 \
#          --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=train-YYYYMMDD,JOB=prepare,DOES=tokenizer cluster/slurm/job_train.sbatch
#   sbatch ... --time=02:00:00 --dependency=afterok:<the job above> \
#          --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=train-YYYYMMDD cluster/slurm/job_train.sbatch
#
# DOES       tokenizer: turn the text into tokens once (no GPU is used for that), then try a few
#            steps of everything on this card, so that a mistake in the code costs minutes of the
#            cheapest job and not a run on every card. Nothing of the trial is a measurement.
#            main,grid (the default): the plan's run, then its short timed pieces.
#            main: the run alone.
# JOB        the directory of this job under runs/$RUN (default: $GPU), e.g. a40-again
# PRECISION  32-bit: the main run with 32-bit arithmetic throughout, instead of the plan's
#
# A stage that finished is not run again, so a job that was cut off can be submitted again with the
# same RUN and JOB. The job stops with code 3, instead of waiting out its time limit, when the node
# cannot read its files in time (SETUP_LIMIT seconds for unpacking and again for the first import,
# READ_LIMIT for a token file; default 600) or when a stop rule of the plan applies; it ends with
# code 1 when nothing has moved for STALL_LIMIT seconds (default 900).
#SBATCH --job-name=gpubench-tr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gpus=1
set -euo pipefail
: "${GPUBENCH_ROOT:?directory with src/ packs/ data/ runs/}" "${GPU:?label for the results, e.g. a100}" "${RUN:?run name}"
PLAN=${PLAN:-train} JOB=${JOB:-$GPU} DOES=${DOES:-main,grid}
OUT=$GPUBENCH_ROOT/runs/$RUN/$JOB
TEXT=$GPUBENCH_ROOT/data/$PLAN/text TOKENS=$GPUBENCH_ROOT/data/$PLAN/tokens
mkdir -p "$OUT"

export GPUBENCH_JOB_START=$(date +%s)
GPUBENCH_JOB_END=${SLURM_JOB_END_TIME:-}
if [ -z "$GPUBENCH_JOB_END" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  GPUBENCH_JOB_END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)" +%s 2>/dev/null || true)
fi
export GPUBENCH_JOB_END
export HF_HUB_OFFLINE=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

stamp() { echo "== +$((SECONDS / 60))m$(printf %02d $((SECONDS % 60)))s $*"; }
stop() { stamp "STOPPED: $*"; exit 3; }
SETUP_LIMIT=${SETUP_LIMIT:-600} READ_LIMIT=${READ_LIMIT:-600} STALL_LIMIT=${STALL_LIMIT:-900}

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ) $JOB: $DOES"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$GPUBENCH_ROOT/src"
cat VERSION 2>/dev/null || true

stamp "environment: unpack onto the node's own disk"
LOCAL=${LOCAL_DISK:-/tmp}/gpubench-${SLURM_JOB_ID:-$$}
trap 'rm -rf "$LOCAL"' EXIT
# Every job compiles for itself: nothing is taken from an earlier job on the same node, and a
# compiled model does not reuse the graph of the one before it. Otherwise the seconds spent
# compiling would depend on what happened to run on the node before.
export TORCHINDUCTOR_CACHE_DIR=$LOCAL/compiled TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
rc=0
ENV_DIR=$(bash cluster/slurm/local_env.sh "${PACK_FILE:-$GPUBENCH_ROOT/packs/venv-train.tar}" "$LOCAL" "$SETUP_LIMIT") || rc=$?
if [ $rc -eq 3 ]; then stop "the environment archive could not be read in $SETUP_LIMIT s"; fi
if [ $rc -ne 0 ]; then ENV_DIR=$GPUBENCH_ROOT/venv-train; stamp "environment: not unpacked, using the one on shared storage"; fi
PY=$ENV_DIR/bin/python

stamp "environment: first import"
rc=0
timeout "$SETUP_LIMIT" "$PY" -c "import numpy, tokenizers, torch, yaml; assert torch.cuda.is_available(); print('check ok:', torch.__version__, numpy.__version__, tokenizers.__version__, torch.cuda.get_device_name(0))" || rc=$?
if [ $rc -eq 124 ]; then stop "the libraries were not imported in $SETUP_LIMIT s"; fi
[ $rc -eq 0 ] || exit $rc
timeout 120 "$PY" -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || true

RUNNER=("$PY" -m gpubench.train_run --plan "configs/plan_$PLAN.yaml" --gpu "$GPU" --tokens "$TOKENS"
        --read-limit "$READ_LIMIT" --stall-limit "$STALL_LIMIT")
if [ "$DOES" = tokenizer ]; then
  stamp "the text as tokens"
  TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=$OMP_NUM_THREADS \
    "$PY" -m gpubench.train_text --plan "configs/plan_$PLAN.yaml" --text "$TEXT" --out "$TOKENS"
  cp "$TOKENS/tokens.json" "$TOKENS/tokenizer.json" "$OUT/"
  stamp "a few steps of everything on this card"
  rm -rf "$OUT/smoke"
  "${RUNNER[@]}" --out "$OUT/smoke" --smoke
else
  stamp "measurement"
  "${RUNNER[@]}" --out "$OUT" --does "$DOES" ${PRECISION:+--precision "$PRECISION"}
fi
stamp "end $(date -u +%FT%TZ)"
