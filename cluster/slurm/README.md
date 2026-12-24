# Running a plan on a Slurm cluster

The same plan, package versions and job shape (one GPU, 4 CPUs, 32 GB of memory) as the cloud runs,
on the GPUs of a shared cluster. Cluster cards have no hourly price, so their results carry
throughput and latency but no cost.

## Set-up (once, on a login node)

```bash
export GPUBENCH_ROOT=/path/on/shared/storage
git clone <this repository> "$GPUBENCH_ROOT/src" && cd "$GPUBENCH_ROOT/src"
cluster/slurm/setup.sh
```

`setup.sh` builds `$GPUBENCH_ROOT/venv` (a standalone Python 3.12 with exactly the package versions
recorded on the cloud runs) and downloads the three models into `$GPUBENCH_ROOT/hf`. Results go to
`$GPUBENCH_ROOT/runs/<run>/<gpu label>/`. `hf` and `runs` may be links to scratch storage: make
them before running the script. Jobs run with `HF_HUB_OFFLINE=1` and never download a model.

The first GPU job fetches vLLM's prebuilt attention kernels (about 1.8 GB, once), so compute nodes
need outbound HTTPS for that one step. Without it vLLM tries to compile the kernels at start-up,
which needs `nvcc` and `ninja` on the node.

## One job for the whole plan

```bash
sbatch --account=<account> --partition=<gpu partition> --time=04:00:00 \
       --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=full-YYYYMMDD,PLAN=full cluster/slurm/job.sbatch
```

`GPU` is the label of the results (`gpubench/gpus.py` lists the known ones). The full plan took
between 1.4 hours (L40S) and 4.2 hours (L4) on the cloud GPUs.

## A chain of short jobs

Where long jobs wait too long, run the plan as a chain of short ones. Each job runs the stages that
fit into its time limit; a stage that was cut off is run again from its start by the next job, so
every stage in the results was measured in one piece.

```bash
export GPUBENCH_ROOT=/path/on/shared/storage RUN=full-YYYYMMDD SBATCH_ACCOUNT=<account>
nohup cluster/slurm/relay.sh a100 <partition[,partition...]> 00:59:00 > relay-a100.log 2>&1 &
```

- Several partitions may be given if they offer the same GPU model: Slurm starts the job in
  whichever is free first.
- The chain ends when `runs/<run>/<gpu>/COMPLETE` exists, after 8 jobs (fourth argument), or when
  two jobs in a row end within three minutes, which means the environment is broken.
- `touch $GPUBENCH_ROOT/runs/$RUN/<gpu>.stop` ends it after the current job.
- The time limit must be longer than the longest stage, or the chain never finishes it. On the cloud
  GPUs the longest stage took 24 minutes (L40S), 69 minutes (A10G) and 101 minutes (L4).

## The reliability job (run once)

```bash
sbatch --account=<account> --partition=<gpu partition> --time=02:00:00 \
       --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=reliability-YYYYMMDD cluster/slurm/job_reliability.sbatch
```

One real vLLM server on one GPU: a watched session (the server's real `/metrics` page, the collector,
open-loop load at two rates, a freeze and a kill) and then fault drills with the supervisor
repairing. See [reliability/README.md](../../reliability/README.md). If
`$GPUBENCH_ROOT/tools/prometheus-*/prometheus` exists (`python -m observability.fetch_prometheus
--dest $GPUBENCH_ROOT/tools`), a Prometheus server runs inside the job for the length of the
session: it listens on localhost only, on a port that was free, keeps its data in a temporary
directory on the node and is stopped before the session ends. It is never started on a login node.

The job ran once, on an A40 on 2026-12-10, 61 minutes; all four steps ended well
([what it showed](../../results/reliability/README.md#a40-one-run-on-a-real-server)).

Before those steps the job runs `probe_hardware.sh` (`STEPS=hardware` runs only that; the job of
2026-12-10 did not run it, because the line that calls it was missing; it ran on its own on
2026-12-12), which writes down what a user without root
can read about the node's hardware: firmware versions, the PCIe link of the card, memory error
counts, temperature and power limits, the board's BIOS version, and whether the kernel log can be
read. It only looks. Its output names serial numbers and device ids, so it stays out of this
repository; [what turned out to be readable](../../results/reliability/README.md#what-a-job-can-read-about-its-hardware-one-look)
will decide what a "GPU health" part can be built on.

## The capacity sweep

```bash
export RATES=4,8,10,12,14,16,20,24
sbatch --account=<account> --partition=<gpu partition> --time=01:15:00 \
       --export=ALL,GPUBENCH_ROOT,RATES,GPU=a40,RUN=capacity-YYYYMMDD cluster/slurm/job_capacity.sbatch
```

The rates are set in the environment and only named in `--export`: written there as
`RATES=4,8,...` the list is split at its commas and the job gets `RATES=4`.

One GPU, one vLLM server, open-loop load at the rates given (requests a second, rising), 120 s
each, until the promise in `capacity/promise.yaml` has broken at two rates in a row
([capacity/README.md](../../capacity/README.md)). Choose the rates around the card's
peak-throughput rate, some below and some above. The server's live log is kept on the node's own
disk during the sweep and copied to the run directory at the end.

The load generator may keep 2,048 requests open. In the A40 run it was 256, which is also how many
requests the server works on at once, and the highest rate reached it; with more room the queue
forms in the server, where a real caller would meet it.

Run on an A40 on 2026-12-16: the server was ready after 307 s, five rates were run, and the job took
17 minutes ([result](../../results/capacity/README.md#a40-the-sweep-of-an-a40)). Run on an A100 on
2026-12-17 with `RATES=18,22,26,30,35,41`: ready after 282 s, five rates, 17 minutes
([result](../../results/capacity/README.md#a100-the-sweep-of-an-a100)).

An earlier attempt, on 2026-12-14, gave no result: the server was allowed 900 s to start and
was not ready in them, so no load was sent and the job ended after 16 minutes. The server log shows
about ten minutes spent loading Python libraries from the shared file system before the server
printed its first line; four days earlier the whole start had taken 321 s on the same partition
([the reliability run](../../results/reliability/README.md#a40-one-run-on-a-real-server)). The job
now allows 1800 s (`START_TIMEOUT`), and the time limit above covers that and the sweep.

## What differs from the cloud runs

- The node is shared. The job gets one whole GPU and 4 CPU cores, but other jobs use the same
  machine's memory bandwidth, file system and remaining GPUs.
- CPU model, driver version and storage differ from the cloud instances; `env.json` records them,
  and lists every job that contributed (`calls`).
- Model load times are dominated by the cluster's shared file system and say nothing about the GPU.

## Bringing results back

Copy `runs/<run>/<gpu label>/` to `results/raw/<gpu label>/` in a checkout and rebuild the tables
and figures (`python -m gpubench.summarize && python -m gpubench.plots`). Server logs and job
output contain user names, host names and file system paths of the cluster: remove them before
publishing.

## Fine-tuning measurement

The fine-tuning module (`docs/PLAN_FINETUNE.md`) has its own environment and job script and does
not change the serving setup:

```bash
cd $GPUBENCH_ROOT/src && cluster/slurm/setup_finetune.sh     # once, on a login node, after setup.sh
sbatch --account=<account> --partition=<gpu partition> --time=01:00:00 \
       --export=ALL,GPU=a100,RUN=finetune-YYYYMMDD cluster/slurm/job_finetune.sbatch
```

One job runs the whole plan (three methods, 18 cells). A method that finished is not run again, so a
job that was cut off is simply submitted again with the same `RUN`.

**The job does not read its environment from shared storage file by file.** The first fine-tuning
job (one A100, 60 minutes) measured nothing: it used 76 seconds of processor time in the hour and
waited for files the rest of it. 41 minutes had passed before the program started, and it was cut
off before the first training step. The same import takes about 80 seconds on a login node, so that
node read the shared storage far slower than usual during that hour; one run does not say whether
the node or the hour was the reason. Since then:

- `setup_finetune.sh` also writes the environment and its Python into one archive
  (`pack_env.sh`, `$GPUBENCH_ROOT/packs/venv-train.tar`). A job unpacks it onto the node's own disk
  (`local_env.sh`) and runs from there: one large file is what shared storage reads fast.
- The weight files are read once from start to end before the model is loaded, with the time in the
  log.
- Every step prints how far into the job it began and has a time limit (`SETUP_LIMIT`, `READ_LIMIT`,
  `STALL_LIMIT` in the job script). A node that cannot read its files ends the job after minutes
  with exit code 3; a run that stops moving writes where every thread stood and ends.

## Compression measurement

The same 7B model with 16-, 8- and 4-bit weights, one after the other in one job
([plan](../../docs/PLAN_COMPRESS.md)). It uses the serving environment, from the node's own disk:

```bash
cd $GPUBENCH_ROOT/src && cluster/slurm/setup_compress.sh     # once, on a login node: downloads 14.4 GB, packs the environment
sbatch --account=<account> --partition=<gpu partition> --time=02:00:00 \
       --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=compress-YYYYMMDD cluster/slurm/job_compress.sbatch
```

The job ends with code 3 when the environment cannot be read in 10 minutes, when a server is not
ready after 30, or when a round of requests does not end in 5. At the end it writes `report.md` and
`report.json` next to the records (`python -m gpubench.compress --run DIR` prints the same).

Run once on an A40 (26 minutes) and once on an A100 (15 minutes) on 2026-12-18:
[records](../../results/raw_compress/README.md). Unpacking the 20 GB environment took 34 s.

## Size measurement

Several sizes of one model family, one after the other in one job
([plan](../../docs/PLAN_SIZE.md), in three parts that are decided one by one). It uses the serving
environment, from the node's own disk:

```bash
cd $GPUBENCH_ROOT/src && cluster/slurm/setup_size.sh size      # once, on a login node: downloads 33.6 GB
sbatch --account=<account> --partition=<gpu partition> --time=02:00:00 \
       --export=ALL,GPUBENCH_ROOT,GPU=a40,RUN=size-YYYYMMDD cluster/slurm/job_size.sbatch
```

`setup_size.sh` takes the parts by name (`size`, `size_h200`, `size_4bit`), says how much it is about
to download and stops if less than 50 GB of room would be left. The job takes the part as `PLAN`
(default `size`); for `PLAN=size_h200` add `--mem=64G`. Every server compiles its graph in the job,
so that every size starts the same way. The job ends with code 3 when the environment cannot be read
in 10 minutes, when a server is not ready after 30, or when a round of requests does not end in 10.
At the end it writes `report.md` and `report.json` next to the records
(`python -m gpubench.size --run DIR` prints the same).

Parts `size` and `size_4bit` ran once each on an A40 (34 and 42 minutes) and on an A100 (20 and
24 minutes) on 2026-12-22 and 2026-12-23 (UTC), and part `size_h200` once on an H200 (14 minutes,
in the interactive partition, where a job may run for one hour at most) on 2026-12-24:
[records](../../results/raw_size/README.md).
