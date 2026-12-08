# The job that measured another server

**2026-12-04, H200 on the shared cluster. Cause known, fixed the same morning.**
Numbers: [evidence/2026-12-04-measured-another-server.md](evidence/2026-12-04-measured-another-server.md).

## Summary

The first H200 job started its inference server on port 8000. On that node the port was already
answered by another user's server. The benchmark's health check asked "does something answer on
this port?", got a yes after 0 seconds, and went on to send its requests to a server that was not
ours. Every request was refused with HTTP 404, no cell was measured, and the stage was nevertheless
recorded as finished. Nothing wrong was published. The job cost about 2 SU and about six hours of
waiting for the next one.

The weakness was not the collision, which is ordinary on a shared machine. It was that three
separate signs of trouble were visible in the job's own output and none of them stopped it.

## Timeline (UTC)

| Time | What happened | Source |
|---|---|---|
| 03:47:14 | Job submitted. | relay log |
| 14:08:52 | Job starts, after ten hours in the queue. The first 19 minutes go to preparing the environment (installing GPU kernel packages). | job log |
| 14:28:19 | The runner starts the first stage and the server. | job log |
| 14:28:20 | `server ready after 0s`. A 7B model takes minutes to load. | job log |
| 14:28:20 | The warm-up of all 14 cells that were tried fails with HTTP 404: `The model qwen2.5-7b does not exist. Valid aliases: m.` | job log |
| 14:28:20 | The quality check sends 450 questions: `0/450 correct in 0.2s`. | job log |
| 14:28:20 | The runner lists three stages as not finished. The stage that measured nothing is not among them: it counts as done. | job log |
| 14:28:21 | Job ends. The scheduler reports it as `COMPLETED`. | job log, relay log |
| 14:28:31 | The relay submits the next job. With the stage marked as done, that job would have skipped it. | relay log |
| 14:33 | Fix committed (`c2ed342`). | git history |
| 17:43:05 | Relay restarted from the updated code, before the queued job starts. | relay log |
| 20:34:03 | Next job starts, picks a free port, checks the server's identity, and measures the stage. | job log of the next job |

## How it was noticed

By a person reading the job log, within minutes, because a job planned for hours had ended after
20. **No check noticed it.** The server was "ready", the stage was "ok", the job was "COMPLETED".

## What the records show

- **The server that answered was not ours.** It knew one model, under the name `m`. Ours is started
  with the name `qwen2.5-7b`.
- **Our server never loaded a model on our GPU.** The GPU sampler has 3 samples for the run: at most
  4 MiB of memory in use and 0 % utilisation. A loaded 7B model takes about 15,000 MiB.
- **Nothing was measured.** 14 of 14 cells failed in the warm-up; 450 quality questions were
  "answered" in 0.2 s, less than a millisecond each.

What is *not* in the repository: the log of our own server process from that job. That process
lived for about one second, until the runner ended the stage, so it can hold little. It is in a
directory on the cluster that was set aside, and was not copied here.

## Why it got through

1. **A fixed port.** Port 8000 for every server, on a node shared with other users.
2. **Readiness meant "something answers".** The health check did not ask who.
3. **A stage that measured nothing was a success.** Cells may fail one by one (for example when a
   prompt does not fit), so a failed cell did not fail the stage. Fourteen of fourteen did not
   either.
4. **Implausible values were logged, not judged.** Ready in 0 s, 0 of 450 correct, an empty GPU.

The fourth point is the uncomfortable one. Had the other server happened to serve a model under
our name, the requests would have succeeded and the job would have measured somebody else's model
on somebody else's GPU, with nothing in the output to show it.

## What was changed

| Change | Where | Tested by |
|---|---|---|
| Every server gets a port that is free at that moment. | `gpubench/servers.py`, `free_port()` | `tests/test_pipeline.py::test_another_server_on_the_port_is_not_mistaken_for_ours` |
| A server is accepted only if it lists our model name at `/v1/models`; otherwise the stage fails with a message saying what answered instead. | `gpubench/servers.py`, `Server.is_ours()` | same test |
| A stage without a single measured cell fails, so the next job runs it again. | `gpubench/runner.py`, `run_stage()` | `tests/test_pipeline.py::test_stage_without_a_single_measured_cell_is_failed` |

## What is still open

- **The identity check compares a name.** vLLM binds its port only after the model is loaded, about
  four minutes after the port was picked. In that window another server can take the port. If it
  also used our model name, it would pass. A random name per run, or a check that the listening
  process is the one we started, would close this. Not done.
- **"Ready but the GPU is empty" is still not a check.** Memory in use on the allocated GPU after
  the server reports ready would have caught this incident whatever the server answered. Not done.
- **Our own server's log from the job** is not in the repository (see above).
