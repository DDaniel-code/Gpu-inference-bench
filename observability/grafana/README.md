# Grafana dashboard

`dashboard.json` describes eleven panels for one vLLM server and its GPU: utilisation, requests
running and waiting, time to first token, time in the queue, whole-answer latency, tokens and
requests per second, KV cache, GPU memory, power and temperature. Each panel's description names
the alert rule in [`../rules.yaml`](../rules.yaml) that watches the same signal.

**Status: written, not loaded.** No Grafana or Prometheus has run for this project yet, so the file
has not been imported anywhere. What is checked (`tests/test_observability.py`) is that it is valid
JSON and that every metric it queries is one that the server (`../metrics.yaml`) or
`../gpu_exporter.py` serves. The page [docs/watch.html](../../docs/watch.html) shows recorded
data without either program.

To use it: scrape the server's `/metrics` and `python -m observability.gpu_exporter` with
Prometheus (both on localhost inside the job), add that Prometheus as a data source in Grafana, and
import the file.
