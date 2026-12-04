#!/bin/bash
# Run a plan as a chain of short jobs, one stage per job, on a partition that allows one job at a
# time and a short time limit. Start it on a login node so that it survives your own disconnects:
#
#   nohup cluster/slurm/relay.sh <gpu label> <partition> <time limit> [max jobs] > relay-<gpu>.log 2>&1 &
#
# Needs GPUBENCH_ROOT, RUN and SBATCH_ACCOUNT in the environment; PLAN defaults to full.
# `touch $GPUBENCH_ROOT/runs/$RUN/<gpu>.stop` ends the chain after the current job.
set -uo pipefail
GPU=${1:?gpu label}; PART=${2:?partition}; LIMIT=${3:?time limit}; MAX=${4:-8}
: "${GPUBENCH_ROOT:?}" "${RUN:?}" "${SBATCH_ACCOUNT:?}"
PLAN=${PLAN:-full}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
LOGS=$GPUBENCH_ROOT/runs/$RUN/_logs
mkdir -p "$OUT" "$LOGS"
for n in $(seq 1 "$MAX"); do
  [ -f "$OUT/COMPLETE" ] && { echo "$(date -u +%FT%TZ) $GPU: complete"; exit 0; }
  [ -f "$OUT.stop" ] && { echo "$(date -u +%FT%TZ) $GPU: stop file found"; exit 0; }
  JOB=$(sbatch --parsable --partition="$PART" --time="$LIMIT" --output="$LOGS/$GPU-%j.out" \
        --export=ALL,GPU="$GPU",RUN="$RUN",PLAN="$PLAN",ONE_STAGE=1 "$HERE/job.sbatch") || { echo "$(date -u +%FT%TZ) $GPU: sbatch failed, retry in 5 min"; sleep 300; continue; }
  JOB=${JOB%%;*}
  echo "$(date -u +%FT%TZ) $GPU: job $JOB submitted ($n of at most $MAX)"
  while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do sleep 60; done
  echo "$(date -u +%FT%TZ) $GPU: job $JOB ended: $(sacct -n -X -j "$JOB" -o State,Elapsed 2>/dev/null | xargs)"
done
[ -f "$OUT/COMPLETE" ] && echo "$(date -u +%FT%TZ) $GPU: complete" || echo "$(date -u +%FT%TZ) $GPU: gave up after $MAX jobs"
