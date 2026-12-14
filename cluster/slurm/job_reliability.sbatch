#!/bin/bash
# One validation job for observability/ and reliability/ on a Slurm cluster: one GPU, one real vLLM
# server. Account, partition and time limit come from the command line, e.g.
#
#   export GPUBENCH_ROOT=/path/on/shared/storage      # holds src/ venv/ hf/ runs/ and, optionally, tools/
#   sbatch --account=<account> --partition=<gpu partition> --time=02:00:00 \
#          --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=reliability-YYYYMMDD cluster/slurm/job_reliability.sbatch
#
# Steps, each in its own directory under runs/<run>/<gpu>/, and each allowed to fail without ending the job:
#   1. session    one server: its real /metrics page, the collector, open-loop load at two rates, then a
#                 freeze and a kill with nobody repairing. If tools/prometheus-*/prometheus exists
#                 (observability/fetch_prometheus.py), Prometheus runs inside this job on localhost,
#                 scrapes the collector and evaluates the same alert rules.
#   2. drills     kill, hang and memory-held with the supervisor repairing: time to detect, time to
#                 recover and where the recovery time went, on a real server.
# STEPS="session kill" runs only those. The four steps ran on an A40 on 2026-12-10
# (results/reliability/a40/).
# Before the steps the job writes down what it can read about the node's hardware without root
# (probe_hardware.sh): firmware versions, the PCIe link, memory error counts, power limits, the kernel log.
# STEPS=hardware does only that. The job of 2026-12-10 did not do it: the call below was missing.
# It ran on its own on 2026-12-12 (results/reliability/README.md has what was readable).
#SBATCH --job-name=gpubench-rel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
set -uo pipefail
: "${GPUBENCH_ROOT:?directory with src/ venv/ hf/ runs/}" "${GPU:?label for the results, e.g. a40}" "${RUN:?run name}"
MODEL=${MODEL:-qwen2.5-7b}
STEPS=${STEPS:-session kill hang memory-held}
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
mkdir -p "$OUT"

export HF_HOME=$GPUBENCH_ROOT/hf HF_HUB_OFFLINE=1          # the model was downloaded beforehand
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
PY=$GPUBENCH_ROOT/venv/bin/python
PROMETHEUS=$(ls "$GPUBENCH_ROOT"/tools/prometheus-*/prometheus 2>/dev/null | head -1)

echo "== job ${SLURM_JOB_ID:-?} partition ${SLURM_JOB_PARTITION:-?} $(date -u +%FT%TZ) steps: $STEPS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
# Is NVIDIA's own monitoring (DCGM) usable by a normal user on this node? Only looked at, not used.
{ echo "== dcgmi"; if command -v dcgmi >/dev/null; then timeout 20 dcgmi discovery -l 2>&1 | head -20; else echo "dcgmi: not on the PATH"; fi; } | tee "$OUT/dcgm.txt"
cd "$GPUBENCH_ROOT/src" || exit 1
cat VERSION 2>/dev/null
# hardware.txt names serial numbers and device ids: it stays in the run directory, out of any repository
bash cluster/slurm/probe_hardware.sh "$OUT/hardware" || echo "hardware probe: exit code $?"
[ "$STEPS" = hardware ] && { echo "== end $(date -u +%FT%TZ)"; exit 0; }
MODEL_PATH=$("$PY" -c "import yaml; from gpubench.runner import download_model; print(download_model(yaml.safe_load(open('configs/models.yaml'))['models']['$MODEL'])[0])") || exit 1

step() { echo; echo "== $1 $(date -u +%FT%TZ)"; shift; "$@"; echo "== exit code $? $(date -u +%FT%TZ)"; }
# a real server: probes may take 10 s, a (re)start 15 min, and an incident may stay open for 25 min
DRILL="$PY -m reliability.drills --engine vllm --model-name $MODEL --model-path $MODEL_PATH --plan configs/plan_full.yaml
       --interval 1 --probe-timeout 10 --slow 5 --fail-after 2 --verify 3 --start-timeout 900 --limit 1500 --max-restarts 3
       --load-rate 1 --load-after 480 --load-timeout 30"

for s in $STEPS; do
  case $s in
    session)     step session "$PY" -m reliability.session --out "$OUT/session" --engine vllm --model "$MODEL" --plan configs/plan_full.yaml \
                   --loads 2:150,8:150 --output-tokens 128 --request-timeout 120 --start-timeout 900 \
                   --calm 20 --hang 30 --after-hang 30 --after-kill 20 --fault-rate 1 ${PROMETHEUS:+--prometheus "$PROMETHEUS"} ;;
    kill)        step "drill: kill" $DRILL --out "$OUT/drills-kill" --faults kill --repeats 2 ;;
    hang)        step "drill: hang" $DRILL --out "$OUT/drills-hang" --faults hang --repeats 2 --hang 120 ;;
    # the memory is held for 4 min, longer than a start takes to reach the GPU, so the first restart finds the card taken
    memory-held) step "drill: memory-held" $DRILL --out "$OUT/drills-memory-held" --faults memory-held --repeats 1 --hold 240 --max-restarts 5 ;;
    *)           echo "unknown step $s" ;;
  esac
done
echo "== end $(date -u +%FT%TZ)"
