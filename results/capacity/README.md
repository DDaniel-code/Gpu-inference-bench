# Capacity records

Open-loop runs judged against a promise by `python -m capacity.plan`
([capacity/README.md](../../capacity/README.md) says how).

| Directory | Server | Where | What it shows |
|---|---|---|---|
| `stub/` | the stub server of the test suite: no model, no GPU, at most 4 requests at a time and 0.2 s each, so 20 requests a second | a laptop, 2026-12-14 | the method finds a known limit: kept at 16.85, broken at 21.30 |
| `a40/` | a real vLLM 0.34.0 server with Qwen2.5-7B on one NVIDIA A40 | a Slurm cluster, 2026-12-16 | the card's limit for this request: kept at 10.07, broken at 11.72 |
| `a40-two-rates/` | a real vLLM 0.34.0 server with Qwen2.5-7B on one NVIDIA A40 | a Slurm cluster, 2026-12-10 | two lower rates, both kept; from the reliability run, before the sweep |

`stub/` holds one directory per rate (`summary.json`, `requests.jsonl`, as written by
`gpubench/openloop.py`), `sweep.json` (the settings and why the sweep ended) and `report.json` /
`report.md` (the judgement). It was made with:

```bash
python -m capacity.sweep --out results/capacity/stub --rates 6,10,14,18,22,26,30 --seconds 20
```

The sweep stopped after 26: two rates in a row had broken the promise, so 30 was not run.

`a40-two-rates/` holds only the report. Its runs are the two loads of the reliability session,
[`results/reliability/a40/session/load-1` and `load-2`](../reliability/README.md#a40-one-run-on-a-real-server):

```bash
python -m capacity.plan --runs results/reliability/a40/session/load-1 results/reliability/a40/session/load-2 \
    --demand 40 --write results/capacity/a40-two-rates
```

## a40/: the sweep of a real card

Made by [`cluster/slurm/job_capacity.sbatch`](../../cluster/slurm/job_capacity.sbatch): short
questions, answers of 128 tokens, 120 s of arrivals per rate. The same files as `stub/`, and the
server's log (`server.log.gz`, paths replaced by `<root>`, `<home>` and `<tmp>`). The table is in
[`a40/report.md`](a40/report.md).

- **The whole answer is what breaks, not the first token.** At 11.72 requests a second 99.9 % of the
  first tokens were still within 2 s, but only 69 % of the answers within 10 s, and 15 % in the last
  third of the run: the server was falling behind.
- At 10.07 every request was in time. The 95th percentile of the whole answer was 8.1 s, against
  5.6 s at 7.88: the room left is small.
- At 14.62 the load generator reached its own limit of 256 requests in flight, so up to 243 requests
  waited on the client's side. That wait is counted, because times start when a request was due. At
  the four lower rates nothing waited there, and requests left within 3 ms of their time, so the two
  rates that set the limit do not depend on it.
- Rates 16, 20 and 24 were asked for and not run: two rates in a row had broken the promise.
- One run per rate, on one card. How much the limit moves from run to run was not measured.

An earlier attempt on 2026-12-14 ended before any load was sent
([what happened](../../cluster/slurm/README.md#the-capacity-sweep)) and left no record here.
