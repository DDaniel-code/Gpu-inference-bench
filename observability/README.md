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
| `cases.py` | Reads those cases: one reading per tick for every signal. |
| `to_prometheus.py` | Writes the rules as a Prometheus rule file ([`prometheus/alerts.yml`](prometheus/alerts.yml)) and the cases as tests for `promtool`. |
| `fetch_prometheus.py` | Downloads one pinned release of Prometheus and refuses it unless its checksum is right. |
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

Status: **the translation exists, the comparison has not been run.** No Prometheus binary has been
downloaded or started yet; that waits for a login on the cluster.

`to_prometheus.py` writes the twelve rules as a Prometheus rule file, kept in
[`prometheus/alerts.yml`](prometheus/alerts.yml), and the 32 cases of `rules_test.yaml` as unit
tests for `promtool test rules`. The tests do not repeat the expectations of `rules_test.yaml`.
They state, for every tick of every case (1,476 checks), whether `rules.py` has the alert firing.
A check that fails is therefore a difference between the two evaluators.

```bash
python -m observability.fetch_prometheus --dest DIR     # on the cluster; Linux x86-64 only
python -m observability.to_prometheus --out OUT
DIR/prometheus-3.13.6.linux-amd64/promtool check rules OUT/alerts.yml
DIR/prometheus-3.13.6.linux-amd64/promtool test rules OUT/alerts_test_1s.yml OUT/alerts_test_500ms.yml
```

Three choices in the translation, each made so that the rule keeps its meaning. They are
predictions from Prometheus's documentation until the tests have run:

- **A window of W seconds is written as the range `[W + one scrape interval]`.** A Prometheus
  range is open on its older side: `[5s]` over one sample a second holds five samples, which
  span four seconds. "No token for 5 s" would become "no token for 4 s". With `[6s]` the range
  holds the same six readings as the window here.
- **A reading that failed is written `stale`, not `_`.** A series that drops out of a scrape is
  marked stale and is absent for the rule at once, as here. A sample that is merely missing
  would let Prometheus go on using the last value for five minutes.
- **A ratio is written `a / (b > 0)`.** Without the filter Prometheus divides by zero, gets +Inf,
  and the alert fires. Here a ratio without a denominator has no value.

Known and not removed by the translation: `increase` and `rate` in Prometheus are extrapolated to
the edges of the range, and for a counter near zero at the start of a series the extrapolation is
cut short. A rule that compares an increase with a number other than zero, or a ratio of two
counters that started at different times, can therefore come out differently. No rule here does
the first; the second is what the comparison will show.

The series in `rules_test.yaml` look like promtool's notation and **count differently**: `1x5` is
five ticks here and six samples there. The generated tests write every value out, so the short
form never reaches promtool.

Not translated: the objectives (`slos`), and a condition with `missing: true` (no rule has one).
For Prometheus to evaluate these rules on a live server, the collector would have to serve its
signals as `gpubench_<signal>`; it writes them to a file only.

The release is pinned in `fetch_prometheus.py`: Prometheus 3.13.6, the newest patch of the
long-term-support line on 2026-12-07. The archive is taken only from the project's release page
on GitHub and must have both the SHA-256 that the release's own `sha256sums.txt` lists and the
one written in the script. Otherwise the download is deleted and nothing is unpacked.

## Limits

- No Prometheus and no Grafana have run. The rule semantics follow Prometheus (pending, `for`,
  counter restarts, histogram quantiles), and the rules exist as a Prometheus rule file, but
  Prometheus has not evaluated them yet.
- The collector polls once per interval (1 s by default). What happens between two ticks is seen
  only through counters and histograms.
- vLLM has no general error counter, and a dead server reports nothing. Errors are therefore taken
  from the callers' side (`rules.merge_requests` with the load generator's records).
- Process states exist on Linux only.
- GPU signals come from `nvidia-smi` for GPU 0 of the job, as in the benchmark.
