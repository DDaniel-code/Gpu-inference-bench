# observability/

Watching one inference server on one GPU: record what it and its host report, and judge the
recording with written-down objectives and alert rules. Separate from `gpubench/`, which measures;
this watches.

Status: developed and tested against the stub server and against the recorded runs in
`results/raw/`. **Not yet run next to a real vLLM server.** Until then the names in
[`metrics.yaml`](metrics.yaml) are taken from vLLM's source, not from a capture of the pinned
version, and the thresholds in [`rules.yaml`](rules.yaml) are starting values.

| File | What it does |
|---|---|
| `collector.py` | Once per interval: the server's `/health` and `/metrics`, the GPU (`nvidia-smi`), the state and CPU time of the server's processes, and how long a small write takes in the directory the server writes to. One JSON line per tick; a signal that could not be read is `null`. |
| `promtext.py` | Reads the Prometheus text format and estimates quantiles from histograms. No dependency. |
| `metrics.yaml` | Which metric of the server is which signal. The one place to change when a server names things differently. |
| `rules.yaml` | Three objectives and twelve alert rules, each with a severity and a "first look". |
| `rules.py` | Evaluates the rules on a series: pending, firing after `for_s`, resolved. Reports how far each objective was met. |
| `rules_test.yaml` | Cases for every rule: a series written in one line, and the alerts expected. |
| `replay.py` | Rebuilds a series from the records of a benchmark stage, so the rules can be run on runs made before the collector existed. |

```bash
python -m observability.collector --server http://127.0.0.1:8011 --out run/series.jsonl --pid <server pid> --probe-dir <dir>
python -m observability.rules run/series.jsonl
python -m observability.replay results/raw/_disturbed/h200/hermes3-llama3.1-8b__vllm --gpu-dir results/raw/h200
```

## Why these signals

The two [incident reviews](../incidents/README.md) each ended with a list of what was not recorded.

- The first (another user's server answered on our port) would have been caught by one comparison:
  the server says ready and the GPU holds no model. That is the rule `ReadyWithEmptyGpu`.
- The second (stalls with an idle GPU, cause not established) lacked the state of the server's
  processes and the latency of the storage they wrote to. The collector records both every tick
  (`procs`, `write_probe_s`), and the rules `GpuIdleWithWork`, `ServerBlockedOnStorage` and
  `StorageSlow` put them side by side the next time it happens.

## What has been checked, and how

- **Every rule has cases** in which it fires and in which it stays quiet; a rule without both fails
  the test suite (`tests/test_rules.py`).
- **`GpuIdleWithWork` against real records.** Replayed over all 26 recorded stages, it fires for
  exactly the idle spans that `python -m gpubench.stalls` finds afterwards: 12 times in the stage
  of the second review, each time 2 s after the stall began (it was noticed by a person after the
  job had ended); 10 times for the short stalls in the cluster stages of the summary; never on AWS.
- **The collector against the stub server**: it follows running and waiting requests, counters and
  the queue-time histogram, keeps its rhythm when the server does not answer or hangs, and reads
  process states from `/proc` (`tests/test_observability.py`).

## Limits

- No Prometheus and no Grafana are involved. The rule semantics follow Prometheus (pending, `for`,
  counter restarts, histogram quantiles) so that the rules can be moved there, but that move has
  not been made or tested.
- The collector polls once per interval (1 s by default). What happens between two ticks is seen
  only through counters and histograms.
- vLLM has no general error counter, and a dead server reports nothing. Errors are therefore taken
  from the callers' side (`rules.merge_requests` with the load generator's records).
- Process states exist on Linux only.
- GPU signals come from `nvidia-smi` for GPU 0 of the job, as in the benchmark.
