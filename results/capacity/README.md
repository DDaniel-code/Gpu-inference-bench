# Capacity records

Open-loop runs judged against a promise by `python -m capacity.plan`
([capacity/README.md](../../capacity/README.md) says how).

| Directory | Server | Where | What it shows |
|---|---|---|---|
| `stub/` | the stub server of the test suite: no model, no GPU, at most 4 requests at a time and 0.2 s each, so 20 requests a second | a laptop, 2026-12-14 | the method finds a known limit: kept at 16.85, broken at 21.30 |
| `a40-two-rates/` | a real vLLM 0.34.0 server with Qwen2.5-7B on one NVIDIA A40 | a Slurm cluster, 2026-12-10 | two rates, both kept: the card's limit is not known |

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

There is no sweep of a real card yet. One was tried on an A40 on 2026-12-14 and ended before any
load was sent ([what happened](../../cluster/slurm/README.md#the-capacity-sweep-no-result-yet)), so
it left no record here.
