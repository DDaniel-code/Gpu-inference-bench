# reliability/

Break one inference server on purpose, notice it, act, check with real requests that it works
again, and keep a record. Repeated several times per fault, so that time to detect and time to
recover are distributions and not single lucky numbers.

Status: developed and tested against the stub server (`gpubench/stub_server.py`) on a laptop.
**Not yet run against a real vLLM server or on a GPU.** The numbers in
[`results/reliability/stub/`](../results/reliability/stub/report.md) therefore describe the
supervisor's logic and timing. They say nothing about how long a real model takes to come back,
which is minutes of loading that the stub does not have.

| File | What it does |
|---|---|
| `faults.py` | Five faults that can be injected into a running server, and how each is undone. |
| `supervisor.py` | Probes the server with a real request every interval, declares it failed, restarts it, and closes the incident only after several correct answers in a row. |
| `drills.py` | Runs fault × repeats, each on a fresh server with steady background load, and writes `incidents.jsonl`, `report.json` and `report.md`. |

```bash
python -m reliability.drills --out drills/ --repeats 5                    # all five faults on the stub
python -m reliability.drills --out drills/ --faults kill,hang --repeats 3
```

The same command takes `--engine vllm --model-name ... --model-path ...` with longer time limits
(`--start-timeout`, `--limit`, `--probe-timeout`) for a real server. That path is written and has
not been tried on a GPU.

## The faults

| Fault | How it is made | Works on a real server |
|---|---|---|
| `kill` | `SIGKILL` to the server's process group | yes (not yet tried) |
| `hang` | `SIGSTOP` to the process group, `SIGCONT` after a while: alive, holding its memory, answering nothing. The stall of the [second incident review](../incidents/2026-12-04-server-stalls.md), made on purpose | yes (not yet tried) |
| `errors` | the stub answers a set share of requests with HTTP 500 | no: needs a proxy in front of the server |
| `slow` | the stub delays every first token | no: needs a proxy |
| `start-failure` | the server is killed and the stub refuses to start for a while, printing an out-of-memory message | no: needs a process that takes the GPU's memory |

The last one stands in for "out of GPU memory". It reproduces what the supervisor sees in that
case (the server is gone and restarts fail until the memory is free), not the cause.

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
- **Requests that failed**: the drills send steady open-loop load throughout (`gpubench/openloop`),
  and count the failed requests by when they were due: before the injection (open when the fault
  hit), during the incident, and after recovery was declared. The last count is the check on the
  supervisor itself and should be zero.

The moment of injection falls on a different part of the probe interval in every repeat (seeded).
Without that, every fault would be injected just before a probe and the time to detect would look
better than it is.

## What has been checked

`tests/test_reliability.py`, all on the stub:

- every fault is detected for the expected reason and the server recovers;
- one bad probe is not an incident, and a healthy server is left alone;
- a server that comes up after every restart, answers `/health`, and fails every request is
  **not** declared recovered: the supervisor uses up its restarts and gives up;
- when the first restart does not fix the service and the second does, recovery is counted from
  the second;
- a server that cannot be started at all ends in "gave up", with the start error in the record;
- no request of the background load fails after recovery was declared.

## Limits

- One server, one supervisor, one remedy. No alert goes to a person; the supervisor's events are a
  list in memory that the drill writes to a file.
- The supervisor is not connected to `observability/` yet: it probes on its own and does not read
  the alert rules.
- A fault is injected into a healthy server at a known time. Partial failures, slow degradation and
  two faults at once are not covered.
- The stub starts in about a second. Time to recover on a real server will be dominated
  by model loading, and the restart limit and timeouts here are not tuned for that.
