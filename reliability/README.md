# reliability/

Break one inference server on purpose, notice it, act, check with real requests that it works
again, and keep a record. Repeated several times per fault, so that time to detect and time to
recover are distributions and not single lucky numbers.

Status: developed and tested against the stub server (`gpubench/stub_server.py`) on a laptop, and
run once against a real vLLM server on one GPU ([below](#the-one-run-on-a-real-server)). The
numbers in [`results/reliability/stub/`](../results/reliability/stub/report.md) describe the
supervisor's logic and timing. They say nothing about how long a real model takes to come back,
which is minutes of loading that the stub does not have; the real run does.

| File | What it does |
|---|---|
| `faults.py` | Five faults that can be injected into a running server, and how each is undone. |
| `supervisor.py` | Probes the server with a real request every interval, declares it failed, restarts it, and closes the incident only after several correct answers in a row. |
| `startup.py` | Splits the start of a vLLM server into its parts, from the server's own log. |
| `gpu_hog.py` | Holds the memory of the job's own GPU for a while (for `memory-held` on a real server). |
| `drills.py` | Runs fault × repeats, each on a fresh server with steady background load, and writes `incidents.jsonl`, `report.json` and `report.md`. |
| `session.py` | One recorded session next to one server, with nobody repairing: load at several rates, then a freeze and a kill. What the collector and the alert rules say, and optionally what a Prometheus inside the same job says. |

```bash
python -m reliability.drills --out drills/ --repeats 5                    # all five faults on the stub
python -m reliability.drills --out drills/ --faults kill,hang --repeats 3
```

The same command takes `--engine vllm --model-name ... --model-path ...` with longer time limits
(`--start-timeout`, `--limit`, `--probe-timeout`) for a real server. That path has run once on a
GPU, for `kill`, `hang` and `memory-held`.

## The one run on a real server

[`cluster/slurm/job_reliability.sbatch`](../cluster/slurm/job_reliability.sbatch) ran once, on
2026-12-10: one job, one A40, one real vLLM server, 61 minutes. Everything else in this directory
is still tested on the stub server only. The records and all the numbers:
[results/reliability/README.md](../results/reliability/README.md#a40-one-run-on-a-real-server).
What it was to answer, and what came out:

- *What does vLLM's `/metrics` page really serve in the pinned version?* All nine names of
  `observability/metrics.yaml`, and the collector's counts agree with the client's.
- *Which alert rules fire while a real server is loaded, frozen (`SIGSTOP`) and killed?* None under
  load; `ServerDown` 3.7 s after the freeze and 3.7 s after the kill. As on the stub, a frozen
  server is seen as down and not as `GpuIdleWithWork`. The other eleven rules have not fired on a
  real server.
- *Does a live Prometheus, scraping the collector on localhost, fire the same alerts as
  `rules.py`?* The same alert, twice, and no other; 4.8 s and 2.8 s later.
- *Time to detect and to recover on a real server?* `kill`: about 1 s and 95 to 100 s. `hang`:
  about 20 s (two probes with a 10 s timeout) and 117 s. `memory-held`: the first restart failed
  with a real CUDA out-of-memory error and the second came up once the card was free. 2, 2 and 1
  repeats: single values, not distributions.
- *Is a restart on the same node faster than the first start?* Yes: 92 to 97 s against 321 s for
  the first start of that job.

What the run did not do: the hardware probe (the line that calls it was missing from the job
script; it ran on its own two days later, see
[what a job can read about its hardware](../results/reliability/README.md#what-a-job-can-read-about-its-hardware-one-look)),
and `errors` and `slow`, which need a proxy.

## The faults

| Fault | How it is made | Works on a real server |
|---|---|---|
| `kill` | `SIGKILL` to the server's process group | yes, tried once (2 repeats) |
| `hang` | `SIGSTOP` to the process group, `SIGCONT` after a while: alive, holding its memory, answering nothing. The stall of the [second incident review](../incidents/2026-12-04-server-stalls.md), made on purpose | yes, tried once (2 repeats) |
| `errors` | the stub answers a set share of requests with HTTP 500 | no: needs a proxy in front of the server |
| `slow` | the stub delays every first token | no: needs a proxy |
| `memory-held` | the server is killed, and while it is restarted the GPU's memory is held by another process, so the first restarts fail. On the stub this is simulated: it refuses to start while a marker file exists | yes (`gpu_hog.py`), tried once (1 repeat) |

`memory-held` is named for what it tests: a restart that finds the card taken. It is not the server
running out of memory while it serves, which is a different failure and is not covered. On a real
server the memory is taken by `gpu_hog.py`, which is built so that it cannot touch another card or
stay behind: it refuses to run unless exactly one GPU is visible (inside a Slurm job that is the
job's own card), ends by itself after the hold time and after a hard time limit, ends when the
process that started it is gone, and is ended by the fault's `clear()` however the drill ends. That
life cycle is tested in dry-run; taking memory on a real GPU is not.

## Detection, action, recovery

- **Detection.** A probe is a chat request for one token, the same API call a user makes. The server
  counts as failed when its process has exited (seen at the next tick), or when `fail_after` probes
  in a row were refused, timed out, got an HTTP error, got an empty answer, or took longer than
  `slow_s`. `/health` is not used: in the `errors` fault it keeps answering 200.
- **Action.** One remedy: kill the process group and start the server again, up to `max_restarts`
  times, with a pause after a start that failed. `SIGKILL` and not `SIGTERM`, because a stopped
  process does not react to `SIGTERM`.
- **Recovery.** The incident is closed after `verify_requests` correct probe answers in a row from
  the restarted server. A process that is up, or a `/health` that answers, does not count. If the
  restarts are used up, the incident is recorded as given up and the supervisor stops.

## What is measured

All times are from the moment of injection, on one clock.

- **Time to detect**: until the supervisor declared the server failed.
- **Time to recover**: until the last of the `verify_requests` correct answers. It includes detection.
- **Where that time went**, as parts that add up to it: detection; starts that failed and the pauses
  after them; stopping the old processes; starting until the server reports ready; the first
  correct answer; the rest of the verification. For a vLLM server the start is split further from
  its log (see below).
- **Requests that failed**: the drills send steady open-loop load throughout (`gpubench/openloop`),
  and count the failed requests by when they were due: before the injection (open when the fault
  hit), during the incident, and after recovery was declared. The last count is the check on the
  supervisor itself and should be zero.

The moment of injection falls on a different part of the probe interval in every repeat (seeded).
Without that, every fault would be injected just before a probe and the time to detect would look
better than it is.

## What a restart costs on a real server

The one drill run on a real server had 92 to 97 s for a restart on a node that had already started
the server once ([records](../results/reliability/README.md#a40-one-run-on-a-real-server)). That is
one node on one day. The wider picture comes from the benchmark: every recorded stage began with
one start of a vLLM server, and its log says where the time went. `python -m reliability.startup` reads the 19 recorded
logs ([table](../results/reliability/startup-phases.md)):

- **On the cluster a start took 212 to 379 s, on the rented cloud instances 64 to 154 s.** With the
  stub's one second replaced by these, time to recover after a kill would be minutes, nearly all
  of it the start.
- **Reading the weights was not the large part on the cluster**: 15 to 58 s, 6 to 15 % of the
  start, in the nine stages that are in the summary.
- **In eight of those nine the largest part came before vLLM wrote its first line**: 62 to 163 s
  (28 to 51 % of the start), against 9 to 31 s on the cloud instances. In that time no model work has begun; Python
  is loading the software. On the cluster the environment and the weights are on shared network
  storage, on the cloud instances on the instance's own disks. What exactly the process waited
  for in that time was not recorded, so "network storage" is the likely reason, not a shown one.
- These were all **first starts in a job**. A restart minutes later on the same node may find the
  files in the node's memory and be faster, or not. That is what the first real kill drill will
  show, and a copy of the environment on the node's local disk is the comparison to make if the
  job's time allows.

## What has been checked

The supervisor's decisions are tested on a clock that the test moves by hand
(`tests/test_supervisor_logic.py`): the supervisor reads the time, waits and probes only through
functions it is given, so the tests state exact times (a frozen server is detected after exactly
`fail_after` time limits, each failed start costs exactly its stop, start and pause) and need no
tolerance. `tests/test_reliability.py` then runs the same against real stub processes:

- every fault is detected for the expected reason and the server recovers;
- one bad probe is not an incident, and a healthy server is left alone;
- a server that comes up after every restart, answers `/health`, and fails every request is
  **not** declared recovered: the supervisor uses up its restarts and gives up;
- when the first restart does not fix the service and the second does, recovery is counted from
  the second;
- a server that cannot be started at all ends in "gave up", with the start error in the record;
- no request of the background load fails after recovery was declared;
- the parts of every recovery add up to its time to recover.

## Limits

- One server, one supervisor, one remedy. No alert goes to a person; the supervisor's events are a
  list in memory that the drill writes to a file.
- The supervisor is not connected to `observability/` yet: it probes on its own and does not read
  the alert rules.
- A fault is injected into a healthy server at a known time. Partial failures, slow degradation and
  two faults at once are not covered.
- The stub starts in about a second. On the real server of the one run, time to recover was one
  start of the server (92 to 97 s); the restart limit and timeouts are not tuned for that.
