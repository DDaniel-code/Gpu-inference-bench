# observability/

Watching one inference server on one GPU: record what it and its host report, and judge the
recording with written-down objectives and alert rules. Separate from `gpubench/`, which measures;
this watches.

Status: developed and tested against the stub server and against the recorded runs in
`results/raw/`, and **run once next to a real vLLM server**, for seven minutes on one A40 on
2026-12-10 ([records](../results/reliability/README.md#a40-one-run-on-a-real-server)). That run
confirmed the names in [`metrics.yaml`](metrics.yaml) against the pinned version and had one rule
of twelve fire, `ServerDown`, for a frozen and for a killed server. The other eleven rules have not
fired on a real server, and the thresholds in [`rules.yaml`](rules.yaml) are still starting values.

| File | What it does |
|---|---|
| `collector.py` | Once per interval: the server's `/health` and `/metrics`, the GPU (`nvidia-smi`), the state and CPU time of the server's processes, and how long a small write takes in the directory the server writes to. One JSON line per tick; a signal that could not be read is `null`. |
| `promtext.py` | Reads the Prometheus text format and estimates quantiles from histograms. No dependency. |
| `metrics.yaml` | Which metric of the server is which signal. The one place to change when a server names things differently. |
| `rules.yaml` | Three objectives and twelve alert rules, each with a severity and a "first look". |
| `rules.py` | Evaluates the rules on a series: pending, firing after `for_s`, resolved. Reports how far each objective was met. |
| `rules_test.yaml` | Cases for every rule: a series written in one line, and the alerts expected. |
| `cases.py` | Reads those cases: one reading per tick for every signal. |
| `to_prometheus.py` | Writes the rules as a Prometheus rule file ([`prometheus/alerts.yml`](prometheus/alerts.yml)) and the cases as tests for `promtool`. |
| `fetch_prometheus.py` | Downloads one pinned release of Prometheus and refuses it unless its checksum is right. |
| `promtool_check.py` | Runs `promtool` on the translated rules, the cases and three controls, and records the result. |
| `export.py` | Serves the collector's latest reading on localhost as `gpubench_<signal>`, for a Prometheus in the same job. |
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

## What the rule evaluator supports

`rules.py` is not Prometheus. It evaluates a small, fixed subset of what a Prometheus alert rule
can say, with the same meaning where the two overlap. `rules.load` refuses a rule file that uses
anything else.

A rule is a list of conditions joined by **and**, a `for_s`, and a severity. A condition is
`<reduction of one signal> <comparison> <number>`:

| In `rules.yaml` | Meaning | Closest PromQL |
|---|---|---|
| `{signal: x, op: ">=", value: 1}` | the latest reading | `x >= 1` |
| `reduce: min` / `max` / `avg`, `window_s: W` | over the readings of the last W seconds | `min_over_time(x[Ws])`, `max_over_time`, `avg_over_time` |
| `reduce: increase`, `window_s: W` | growth of a counter over W seconds; a counter that goes down has restarted, and what it shows afterwards is counted in full | `increase(x[Ws])` |
| `reduce: rate`, `window_s: W` | that growth per second | `rate(x[Ws])` |
| `reduce: p50` / `p95` / `p99`, `window_s: W` | quantile of a histogram from the observations made inside the window, linear inside a bucket | `histogram_quantile(0.95, increase(x_bucket[Ws]))` |
| `over: y` | the reduction of `x` divided by the same reduction of `y` | `increase(x[Ws]) / increase(y[Ws])` |
| `missing: true` | what the condition is when the signal could not be read (default: it does not hold) | roughly `absent(x)` |
| `for_s: N` | all conditions held at every tick for N seconds | `for: Ns` |

Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`, against a number only.

**Not supported:** `or` and `unless` between conditions; arithmetic other than the one ratio;
comparing two signals with each other; label matchers and `by` / `without` (the collector has
already summed a metric over its labels, which is right for one server with one model and wrong
for more); functions not in the table (`predict_linear`, `deriv`, `changes`, `offset`, subqueries);
recording rules; alert labels, annotations with templates, grouping, inhibition and silences;
`keep_firing_for`. The objectives report (`slo_report`, share of ticks that were good) has no
Prometheus counterpart; it is not an error-budget burn rate.

**Where the numbers can differ from Prometheus although the rule reads the same:**

- `increase` and `rate` here are the sum of the steps between the readings inside the window.
  Prometheus extrapolates to the edges of the window, so its value is slightly larger for a
  counter that grows steadily. A rule that compares with zero (`TokensStopped`) is not affected.
- A window here includes every reading at most W seconds old, the newest one included.
- Rules are evaluated at every tick of the collector (1 s). Prometheus evaluates at its own
  interval and reads the newest sample up to five minutes old; here a reading that is missing is
  missing at once.
- A quantile that falls into the `+Inf` bucket is reported as the last finite bound, as in
  Prometheus. With fewer than two readings in the window there is no value.

## Asking Prometheus whether it agrees

Status: **checked with `promtool` 3.13.6 on 2026-12-08, and it agrees in every case.** The result
is in [`results/observability/promtool.md`](../results/observability/promtool.md). The Prometheus
server itself has run once, inside the job on the A40, scraping `export.py` on localhost: it fired
`ServerDown` for the same two events as `rules.py`, 4.8 s and 2.8 s later, and nothing else.

`to_prometheus.py` writes the twelve rules as a Prometheus rule file, kept in
[`prometheus/alerts.yml`](prometheus/alerts.yml), and the 33 cases of `rules_test.yaml` as unit
tests for `promtool test rules`. The tests do not repeat the expectations of `rules_test.yaml`.
They state, for every tick of every case (1,526 checks), whether `rules.py` has the alert firing.
A check that fails is therefore a difference between the two evaluators. None failed.

```bash
python -m observability.fetch_prometheus --dest DIR     # Linux x86-64 only
python -m observability.promtool_check --promtool DIR/prometheus-3.13.6.linux-amd64/promtool --write
python -m observability.to_prometheus --out OUT          # only the files, to run promtool by hand
```

Two choices in the translation are needed for that agreement. `promtool_check` shows it with
**controls**: the same translation with one choice undone, which promtool must reject in the
cases named for it and in no other. A third control turns one expectation around, to show that
the tests can fail at all.

- **A window of W seconds is written as the range `[W + one scrape interval]`.** A Prometheus
  range is open on its older side: `[5s]` over one sample a second holds five samples, which
  span four seconds. With `[5s]`, `TokensStopped` fired one second early (at 13 s instead of
  14 s) and `StorageSlow` ended one second early.
- **A reading that failed is written `stale`, not `_`.** A series that drops out of a scrape is
  marked stale and is absent for the rule at once, as here. Written as a sample that is merely
  missing, Prometheus went on using the last value: `GpuHot` fired for ten seconds on a GPU
  whose temperature could no longer be read.

A third choice is a precaution that no case needs: a ratio is written `a / (b > 0)`. Where both
counters stand still Prometheus computes 0/0, which is not a number and fires nothing, with or
without the filter. The filter matters only if `a` grew while `b` did not, which the two counters
used here (failed requests, ended requests) cannot do.

Known and not removed by the translation: `increase` and `rate` in Prometheus are extrapolated to
the edges of the range, and for a counter near zero at the start of a series the extrapolation is
cut short. A rule that compares an increase with a number other than zero can therefore come out
differently. No rule here does that, and no case showed a difference.

**What the check does not show.** The cases are short, regular series written by hand, with one
sample per tick and the rules evaluated at every tick. A live Prometheus scrapes at its own
moments and evaluates at its own interval. The pieces for that comparison exist and have not run
with a real Prometheus: the collector can serve its latest reading as `gpubench_<signal>`
(`export.py`), and `reliability/session.py` starts a Prometheus next to it, on localhost, for the
length of one session, and sets its alerts beside those of `rules.py`. `ClientErrors` is left out
there: its two signals come from the load generator's records, not from the collector.

The series in `rules_test.yaml` look like promtool's notation and **count differently**: `1x5` is
five ticks here and six samples there. The generated tests write every value out, so the short
form never reaches promtool.

Not translated: the objectives (`slos`), and a condition with `missing: true` (no rule has one).

The release is pinned in `fetch_prometheus.py`: Prometheus 3.13.6, the newest patch of the
long-term-support line on 2026-12-07. The archive is taken only from the project's release page
on GitHub and must have both the SHA-256 that the release's own `sha256sums.txt` lists and the
one written in the script. Otherwise the download is deleted and nothing is unpacked.

## Limits

- Grafana has not run. A Prometheus server has run once, for one session in which one rule fired;
  for the other eleven rules the agreement with Prometheus rests on its test tool and the written
  cases (above).
- A reading of a server that does not answer takes two timeouts (2 s with the defaults), so the
  collector reads a frozen server every 3 s instead of every second.
- The collector polls once per interval (1 s by default). What happens between two ticks is seen
  only through counters and histograms.
- vLLM has no general error counter, and a dead server reports nothing. Errors are therefore taken
  from the callers' side (`rules.merge_requests` with the load generator's records).
- Process states exist on Linux only.
- GPU signals come from `nvidia-smi` for GPU 0 of the job, as in the benchmark.
