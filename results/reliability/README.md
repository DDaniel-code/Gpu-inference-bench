# Fault drills

Records of `python -m reliability.drills` ([reliability/README.md](../../reliability/README.md)).

| Directory | Server | Where |
|---|---|---|
| `stub/` | the stub server of the test suite (`gpubench/stub_server.py`): no model, no GPU | a laptop |

`startup-phases.md` is something else: where the start-up time of the recorded vLLM servers went,
read from the server logs in `results/raw/` by `python -m reliability.startup --write`. It says what a
restart will cost on a real server before any drill has run there.

There is no drill against a real vLLM server yet. The times in `stub/` describe the supervisor
(how fast it notices, whether it declares recovery correctly); the stub restarts in about a
second, which a real model does not.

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
