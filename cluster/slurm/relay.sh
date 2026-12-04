#!/bin/bash
# Run a plan as a chain of short jobs where the queue for long jobs is too slow: each job runs the
# stages that fit into its time limit, the next one continues. Start it on a login node so that it
# survives your own disconnects:
#
#   nohup cluster/slurm/relay.sh <gpu label> <partition[,partition...]> <time limit> [max jobs] > relay-<gpu>.log 2>&1 &
#
# With several partitions (they must offer the same GPU model) Slurm starts the job in whichever is
# free first. Needs GPUBENCH_ROOT, RUN and SBATCH_ACCOUNT in the environment; PLAN defaults to full.
# WAIT_FOR=<job id> first waits for a job of this run that is already queued.
# `touch $GPUBENCH_ROOT/runs/$RUN/<gpu>.stop` ends the chain after the current job.
set -uo pipefail
GPU=${1:?gpu label}; PART=${2:?partition}; LIMIT=${3:?time limit}; MAX=${4:-8}
: "${GPUBENCH_ROOT:?}" "${RUN:?}" "${SBATCH_ACCOUNT:?}"
PLAN=${PLAN:-full}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$GPUBENCH_ROOT/runs/$RUN/$GPU
LOGS=$GPUBENCH_ROOT/runs/$RUN/_logs
mkdir -p "$OUT" "$LOGS"
say() { echo "$(date -u +%FT%TZ) $GPU: $*"; }
wait_for() {   # until the job has left the queue; a failing squeue counts as "still there"
  while :; do
    q=$(squeue -h -j "$1" -o %T 2>&1) && [ -z "$q" ] && break
    case $q in *"Invalid job id"*) break ;; esac
    sleep 60
  done
  say "job $1 ended: $(sacct -n -X -j "$1" -o Partition,State,Elapsed 2>/dev/null | xargs)"
}
[ -n "${WAIT_FOR:-}" ] && { say "waiting for job $WAIT_FOR"; wait_for "$WAIT_FOR"; }
quick=0
for n in $(seq 1 "$MAX"); do
  [ -f "$OUT/COMPLETE" ] && { say "complete"; exit 0; }
  [ -f "$OUT.stop" ] && { say "stop file found"; exit 0; }
  [ "$quick" -ge 2 ] && { say "two jobs in a row ended within 3 minutes, giving up; see $LOGS"; exit 1; }
  cd "$GPUBENCH_ROOT" || exit 1     # sbatch needs a working directory that still exists after a code update
  JOB=$(sbatch --parsable --partition="$PART" --time="$LIMIT" --requeue --output="$LOGS/$GPU-%j.out" \
        --export=ALL,GPU="$GPU",RUN="$RUN",PLAN="$PLAN" "$HERE/job.sbatch") || { say "sbatch failed, retry in 5 min"; sleep 300; continue; }
  JOB=${JOB%%;*}
  say "job $JOB submitted ($n of at most $MAX)"
  wait_for "$JOB"
  secs=$(sacct -n -X -j "$JOB" -o ElapsedRaw 2>/dev/null | xargs)
  if [ "${secs:-999}" -lt 180 ]; then quick=$((quick + 1)); else quick=0; fi
done
[ -f "$OUT/COMPLETE" ] && say "complete" || say "gave up after $MAX jobs"
