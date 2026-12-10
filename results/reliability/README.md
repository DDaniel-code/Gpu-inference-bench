# Fault drills

Records of `python -m reliability.drills` ([reliability/README.md](../../reliability/README.md)).

| Directory | Server | Where |
|---|---|---|
| `stub/` | the stub server of the test suite (`gpubench/stub_server.py`): no model, no GPU | a laptop |
| `a40/` | a real vLLM 0.34.0 server with Qwen2.5-7B on one NVIDIA A40 (48 GB): one watched session and three kinds of drill, one job | a Slurm cluster, 2026-12-10 |

`startup-phases.md` is something else: where the start-up time of the recorded vLLM servers went,
read from the server logs in `results/raw/` by `python -m reliability.startup --write`. It was the
estimate of what a restart costs before any drill had run on a real server.

The times in `stub/` describe the supervisor (how fast it notices, whether it declares recovery
correctly); the stub restarts in about a second, which a real model does not. `a40/` is the one
run on a real server so far, described [below](#a40-one-run-on-a-real-server).

Each directory holds:

- `incidents.jsonl`: one line per drill, with the moment of injection, time to detect (`mttd_s`),
  time to recover (`mttr_s`) and its parts (`phases`), the reason the supervisor gave, every restart, the supervisor's
  events, and the counts of the background load's requests by when they were due;
- `report.json`: the settings of the run and the distributions per fault;
- `report.md`: the same as a table.

`stub/` was made with:

```bash
python -m reliability.drills --out results/reliability/stub --repeats 5
```

The run also leaves a `work/` directory with the server logs of every drill; it is not kept here.
The moments of injection are seeded, so a new run injects at the same points of the probe rhythm;
the measured times still differ a little from run to run.

## a40/: one run on a real server

One job of `cluster/slurm/job_reliability.sbatch`, 61 minutes on one A40, 2026-12-10 10:20 to
11:21 UTC, code `c2c04ea`. All four steps ended with exit code 0. It is one run on one node with
one model: the numbers below are what happened that hour, with 2, 2 and 1 repeats, not distributions.

### session/: a watched server under load, then frozen, then killed

`session.json` is the summary; `series.jsonl` the collector's readings, one a second;
`metrics-raw.txt` the server's `/metrics` page as served; `prometheus-alerts.json` what the
Prometheus server inside the job (3.13.6, localhost only) reported.

- **The metric names.** vLLM 0.34.0 serves all nine names of `observability/metrics.yaml`. The
  collector's counts agree with the client's: when the two loads ended the server had counted
  1,494 first tokens, and 304 + 1,190 requests had been sent.
- **Load.** 2 requests a second for 150 s: 304 of 304 answered, time to first token counted from
  the moment each request was due 0.10 s at the median and 0.17 s at the 99th percentile. 8 a
  second for 150 s: 1,190 of 1,190, 0.13 s and 0.27 s, at most 0.35 s. Nothing waited in the
  server's queue and no alert fired in these 300 s.
- **Freeze (`SIGSTOP`, 30 s).** `rules.py` has `ServerDown` firing 3.7 s after the freeze and
  resolved 0.7 s after it ended. As on the stub, a frozen server is seen as down and not as
  `GpuIdleWithWork`: it does not serve its metrics either.
- **Kill.** `ServerDown` fires 3.7 s after the kill.
- **Prometheus against `rules.py`.** The same alert, twice, and no other. Prometheus has it firing
  4.8 s later for the freeze and 2.8 s later for the kill (its answers were read back in steps of
  1 s, so each figure is good to about a second). The freeze is 2.0 s further behind than the
  kill, and a reading of a frozen server takes 2.07 s instead of 0.09 s, because the health check
  and the metrics page each wait for their 1 s timeout: `rules.py` dates a reading by its start,
  Prometheus can only see it once it is finished. `QueueNotDraining` was pending in
  Prometheus for one evaluation (four requests waited right after the freeze ended) and never
  fired, in either.
- **While the server was frozen the collector read every 3 s instead of every second** (10 gaps
  longer than 1.5 s in 426 readings).
- **Of the twelve alert rules only `ServerDown` has fired on a real server.** The other eleven
  showed here only that they stay quiet under this load.
- During the freeze and after the kill a load of 1 request a second ran for 100 s: 23 of 100 failed.
- The first start of the server took 321 s, 177 s of it before vLLM wrote its first log line.

### drills-kill/, drills-hang/, drills-memory-held/: the supervisor repairing a real server

A probe every second with a timeout of 10 s, failed after 2 bad probes in a row, recovered after 3
correct answers in a row; a background load of 1 request a second.

| Fault | Repeats | Seconds to detect | Seconds to recover | Of that, the new start | Requests that failed after recovery was declared |
|---|---|---|---|---|---|
| `kill` | 2 | 0.98, 1.06 | 100.1, 95.2 | 97.1, 92.0 | 0 of 763 |
| `hang` (frozen for 120 s) | 2 | 20.1, 20.9 | 117.4, 117.1 | 93.1, 92.0 | 0 of 724 |
| `memory-held` (card held for 240 s) | 1 | 3.3 | 342.7 | 93.1 | 0 of 137 |

- **Recovery is one start of the server, 92 to 97 s.** Every fault was detected and repaired, and
  the supervisor never gave up.
- **The 20 s to detect a hang is the setting**, two probes that each wait their 10 s timeout, not a
  property of the server.
- **`memory-held`: the first restart really failed.** vLLM ended with CUDA out of memory (0.64 GiB
  free of 44.4 GiB, `work/memory-held-0/server-restart-1.log.gz`), the supervisor waited and tried
  again, and the second start came up. The 342.7 s are set by the drill, which holds the card for
  240 s; they say the supervisor outlasts a taken card, not how long that takes in general.
- While a server was down nearly every request failed (190 of 196, 231 of 235, 337 of 343): there
  is one server and nothing in front of it.
- In two of the five drills one request that was due just before the injection failed. The
  requests of the drill load are not kept one by one, so whether it was still unanswered when the
  fault came is likely and not checked.
- **A restart on the same node was much faster than the estimate.** `startup-phases.md` has 212 to
  379 s for a first start on the cluster. Here the session's first start took 321 s and every
  later start in the same job 92 to 108 s. The logs show the compiled graph being reused from the
  first start (20 s less); the time before the first log line fell from 177 s to about 30 s, most
  likely because the files were in the node's memory by then.

### What this run did not do

- **The hardware probe did not run.** The job's header described `probe_hardware.sh` and the line
  that calls it was missing. It is there now, with a test; nothing is known yet about what a job
  can read of its node's hardware.
- NVIDIA's own monitoring: `dcgmi discovery -l` answered for a normal user and listed all four
  cards of the node, not only the job's. Reading values through it was not tried.
- `errors` and `slow` still exist only on the stub; they need a proxy in front of a real server.
- Server logs are kept (`work/`, compressed), with the site's directories replaced by `<root>`
  and `<home>`.
