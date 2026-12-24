#!/bin/bash
# The size measurement on a Slurm cluster: one GPU, several sizes of one model family one after the
# other (configs/plan_size*.yaml, docs/PLAN_SIZE.md). The parts size and size_4bit have run on an A40 and
# an A100, size_h200 on an H200.
# Account, partition and time limit come from the command line, e.g.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ venv/ packs/ hf/ runs/
#   cluster/slurm/setup_size.sh size                  # once, on a login node: the models of that plan
#   sbatch --account=<account> --partition=<gpu partition> --time=02:00:00 \
#          --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=size-YYYYMMDD cluster/slurm/job_size.sbatch
#
# PLAN picks the part: size (four sizes at 16 bits, for an A40 or an A100; the default), size_h200
# (7B, 14B and 32B at 16 bits, add PLAN=size_h200 to --export and --mem=64G to the command) or
# size_4bit (the 4-bit versions of 7B, 14B and 32B).
#
# The environment runs from the node's own disk, like the compression job's. The job gives up with
# code 3 instead of waiting out its time limit when storage is too slow (SETUP_LIMIT seconds for
# unpacking and again for the first import, default 600), when a server is not ready after 1800 s,
# or when a round of requests does not end in 600 s (both set in the plan).
#
# Every server compiles its graph in the job (VLLM_DISABLE_COMPILE_CACHE=1). In the compression runs
# the 7B server found a graph from an earlier start, kept half a GiB less for itself than the others,
# and the room for conversations could not be compared like for like.
#
# All sizes of a plan belong in one job: the 7B model is the baseline of that job. Submitting again
# with the same RUN runs only what is missing; the results then come from more than one job and
# possibly more than one card, which env.json records (calls).
#SBATCH --job-name=gpubench-z
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
set -euo pipefail
: "${GPUBENCH_ROOT:?directory with src/ venv/ packs/ hf/ runs/}" "${GPU:?label for the results, e.g. a40}" "${RUN:?run name}"
PLAN=${PLAN:-size}
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
mkdir -p "$OUT"

export HF_HOME=$GPUBENCH_ROOT/hf HF_HUB_OFFLINE=1          # the models were downloaded beforehand
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export VLLM_DISABLE_COMPILE_CACHE=1                      # every server compiles its own graph: the same start for every size

stamp() { echo "== +$((SECONDS / 60))m$(printf %02d $((SECONDS % 60)))s $*"; }
stop() { stamp "STOPPED: $*"; exit 3; }
SETUP_LIMIT=${SETUP_LIMIT:-600}

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$GPUBENCH_ROOT/src"
cat VERSION 2>/dev/null || true

stamp "environment: unpack onto the node's own disk"
LOCAL=${LOCAL_DISK:-/tmp}/gpubench-${SLURM_JOB_ID:-$$}
trap 'rm -rf "$LOCAL"' EXIT
rc=0
ENV_DIR=$(bash cluster/slurm/local_env.sh "${PACK_FILE:-$GPUBENCH_ROOT/packs/venv.tar}" "$LOCAL" "$SETUP_LIMIT") || rc=$?
if [ $rc -eq 3 ]; then stop "the environment archive could not be read in $SETUP_LIMIT s"; fi
if [ $rc -ne 0 ]; then ENV_DIR=$GPUBENCH_ROOT/venv; stamp "environment: not unpacked, using the one on shared storage"; fi
PY=$ENV_DIR/bin/python

stamp "environment: first import"
rc=0
timeout "$SETUP_LIMIT" "$PY" -c "import torch, vllm, transformers; assert torch.cuda.is_available(); print('check ok:', torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.get_device_name(0)); print('vllm is read from', vllm.__file__)" || rc=$?
if [ $rc -eq 124 ]; then stop "the libraries were not imported in $SETUP_LIMIT s"; fi
[ $rc -eq 0 ] || exit $rc
timeout 120 "$PY" -m pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || true

stamp "measurement"
rc=0
"$PY" -m gpubench.runner --plan "configs/plan_$PLAN.yaml" --models configs/models_size.yaml --gpu "$GPU" --out "$OUT" \
  --min-left-min 15 ${SLURM_JOB_END_TIME:+--stop-before "$SLURM_JOB_END_TIME"} || rc=$?
if [ $rc -ne 0 ]; then stamp "the measurement ended with code $rc"; exit $rc; fi
stamp "report"
"$PY" -m gpubench.size --run "$OUT" --plan "configs/plan_$PLAN.yaml" --write "$OUT" || stamp "no report: read the records by hand"
stamp "end $(date -u +%FT%TZ)"
