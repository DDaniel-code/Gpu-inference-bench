# Server stalls with an idle GPU

**2026-12-04, H200 on the shared cluster, Hermes 3 on vLLM. Cause not established.**
Numbers: [evidence/2026-12-04-server-stalls.md](evidence/2026-12-04-server-stalls.md). Section
numbers below (§1 to §6) point into that file.

## Summary

For six minutes the inference server kept stopping in the middle of timed repeats: 12 times, for
2.5 to 14.5 seconds each, 76 seconds in all, a quarter of the timed seconds of the stage (24.7 %).
During every stop the GPU did nothing: it reported no work, drew its idle power and cooled down.
The same server on the same node had no such stop in the stage before or in the stage after.

The stage was set aside and measured again a day later, without a stall. So no number in the
summary comes from the disturbed stage.

**What is known:** the time was lost on the host side of the server, not in the GPU, and during
these stalls the server's front process was not running on time. **What is not known:** what held
it. The explanation acted on at the time (the server's log was on a network file system) fits the
records but is not shown by them. This review does not close the question; it lists what would.

Looking for the same pattern elsewhere turned up something that had not been seen: ten shorter
stalls, 2.5 to 4 s each, in the cluster measurements that *are* in the summary (§6). They look
different from the ones in this stage and are covered in [their own section](#the-shorter-stalls-in-the-published-cluster-numbers).

## Timeline (UTC)

| Time | What happened | Source |
|---|---|---|
| 20:34:03 | Job starts. | job log |
| 20:36 to 20:43 | Stage 1, Qwen2.5 on vLLM: no stall, repeats agree within 0.6 %. | §2 |
| 20:43 to 20:55 | Stage 2, the Transformers baseline: no stall. | §2 |
| 20:56:00 | Stage 3 starts: Hermes 3 on vLLM. The server needs 379 s to start (307 s in the second measurement). | §2 |
| 21:02:25 | First timed repeat. | repeats.jsonl |
| 21:03:17 | First idle span, 4 s, with a single request in flight. | §1 |
| 21:04:42 | Longest span, 14.5 s. The repeat takes 17.45 s; the other two repeats of the cell took 3.12 s. | §1, §4 |
| 21:08:03 | Last span inside a timed repeat, 9.5 s. | §1 |
| 21:08:42 | Last timed repeat ends. The quality check that follows takes 15.0 s for 450 questions (1.5 s in the second measurement). | job logs |
| 21:09:13 | Stage 4 starts, Granite on vLLM: no stall, repeats agree within 1.2 %. | §2 |
| 21:18:16 | Job ends. | job log |
| 21:26 | The live server log is moved to node-local storage (commit `acf7209`); the stage is set aside and queued again. | git history, relay log |
| next day, 18:23 to 18:32 | Second measurement of the stage: no stall, repeats agree within 0.8 %. | §2 |

Cost: 26 minutes of an H200 for the job that measured again (about 2.6 SU), and 21 hours until
the stage was complete.

## How it was noticed

By a person looking over the results after the job had ended: three repeats of one cell had taken
3.12 s, 3.12 s and 17.45 s. **No check noticed it.** The job finished normally, every request had
succeeded, and the stage was recorded as ok. If the stalls had been spread evenly over the
repeats, the cells would have agreed with each other and the stage would have gone into the
summary as a slow card.

## What the records show

1. **The GPU was idle, not slow.** In all 12 spans utilisation was at most 5 %, power fell to 124
   to 126 W and the temperature to 30 to 33 °C (§1). The card answered the sampler every 0.5 s
   throughout.
2. **The node did not stop completely.** The GPU sampler, which runs in the same job, never
   skipped a sample: the longest gap between two samples is 0.50 s (§2). The load generator kept
   running too. That is all this shows: the sampler's thread got processor time twice a second
   and the GPU driver answered it. How much processor time the server's processes received, what
   the disks were doing and what went on inside the server was not recorded.
3. **It was limited to this one server process.** Before and after, in the same job on the same
   node: 0 spans in 42 and 42 timed repeats (§2).
4. **The server's front process was late.** vLLM runs as two processes: a front process that
   speaks HTTP, and an engine process that drives the GPU. The front process writes a status line
   every 10 s. In this stage 8 of those lines came 4 to 18 s late, and 7 of the 8 late gaps
   overlap an idle span (§3). In the three other vLLM stages on this card no line is late (§2).
5. **Stalls hit requests in every state.** Some spans cover requests that had not received a
   first token, others requests that were in the middle of their answer (§1, last two columns).
6. **The longest stall, request by request (§4).** Sixteen requests start together. One finishes
   normally at 1.55 s. The other 15 receive their first tokens on time, then nothing; all 15
   answers end at 15.91 s, in the same instant. The request that was sent at 1.55 s to replace the
   finished one waits until 15.95 s for its first token and then completes at normal speed.
7. **No kernel compilation was reported.** vLLM warns when it has to compile a GPU kernel while
   serving. This stage has 0 such warnings. The monitor does work: the Granite stage has one, and
   no stall (§5).
8. **The front process writes to the log for every request**: 2,585 lines in the stage, next to
   31 status lines (§5). At the time that log was a file on a network file system.

## Explanations considered

| | Explanation | Speaks for it | Speaks against it, or is missing | Status |
|---|---|---|---|---|
| A | The front process was blocked while writing its log to the network file system. | Its own 10-second timer was late during the stalls (4). It writes one line per request (8). Item 6 is what one would see if the engine had finished its work and the front process was not passing results or new requests on. After the log was moved, the second measurement had no stall and no late line. Slower start-up (379 s against 307 s) could mean slow storage at the time: reading the weights took 110 s in this start, against 15 to 58 s in the nine other cluster starts ([table](../results/reliability/startup-phases.md)). | The vLLM stages before and after wrote the same 2,585 lines to the same file system without a stall. One clean run on another day is not a controlled comparison. Nothing measured the file system. Anything else that stopped the front process would look the same. | **Plausible, not shown** |
| B | The engine process itself paused. | The GPU was idle (1). | The records cannot tell this from A: the load generator stores the first token and the end of an answer, not the tokens in between, so it is not known whether answers stopped half-way or were complete and held back. | **Open** |
| C | The node or the whole job stopped completely. | | The sampler and the load generator ran through (2). | **Ruled out**, but only the complete stop: a node on which our server got little processor time or slow storage is F |
| D | The GPU or its driver had a fault, or the card was throttled. | | An idle, cool card is the opposite of throttling (1). Driver error messages are in the kernel log, which a normal user cannot read. | **Unlikely**, not fully excluded |
| E | GPU kernels were compiled while serving. | | No warning, although the monitor works (7). Stalls also hit the third repeat of cells whose first two had run cleanly. | **Not supported** |
| F | Another job on the shared node competed for processor time, memory or storage. | The node is shared, and a stall that comes and goes within six minutes fits something external. | No data of any kind: nothing recorded what else ran on the node or how much processor time our processes received. The slow start of this server (see A) fits a busy node as well as slow storage. The sampler running on time (2) does not speak against this: it needs a few milliseconds twice a second. | **Open** |

## What cannot be concluded

That the log on the network file system was the cause. Moving it was the right thing to do first,
because it was cheap and removed a real dependency of the measured server on shared storage. But
"the problem did not come back after the change" is one observation on another day, and the two
neighbouring stages are a direct counter-example to "the log location is enough to cause it".

## What data would decide it

None of this is recorded today.

| Missing | What it would tell |
|---|---|
| State of the two server processes, sampled every second: running, waiting for storage, or waiting for work; processor time received | A from B from F, directly. |
| How long a small write to the log's file system takes, measured every second | Whether storage stalled at the moment the server did. |
| The server's own counters as a time series (requests running and waiting, time spent queued) instead of one line per 10 s | Whether the engine had work during a stall. |
| Arrival time of every token at the client, not only the first and the last | Whether answers stopped half-way (engine) or were finished and held back (front process). |
| A stack sample of the front process during a stall | Where exactly it was waiting. |
| Processor and memory pressure of the job | F. |
| A controlled comparison: the same stage with the log on shared and on local storage, alternating in one job | A, as an experiment instead of an anecdote. Costs a few SU. |

A stall is short and does not announce itself, so these have to be recorded all the time, not
after the fact. That is the reason for the monitoring work that comes next. This review will be
updated when a stall has been caught with that data.

## What was changed

| Change | Where | Kind |
|---|---|---|
| The live server log is written to node-local storage and copied to the results when the stage ends. | `gpubench/runner.py` (`GPUBENCH_LIVE_LOG_DIR`) | Removes the likeliest cause. Not a detection. |
| The stage was set aside, kept, and measured again; directories starting with `_` are not summarised. | `results/raw/_disturbed/`, `gpubench/summarize.py` | Keeps the disturbed numbers out of the results. |
| A rule that finds such stalls in the records of any run: idle GPU spans inside timed repeats. One span of 5 s or more, or 2 % of the timed seconds idle, marks a stage as stalled. | `gpubench/stalls.py`, `python -m gpubench.stalls` | **Detection, added with this review.** |
| The test suite fails if a stage in the summary is marked as stalled, and checks that the rule does mark the stage of this review. | `tests/test_incidents.py` | Detection. |

Limits of the rule, stated plainly:

- It runs on finished records. It does not notice a stall while it happens.
- Its two thresholds were set after seeing one incident. That incident is far from them (24.7 %
  idle and 14.5 s, against at most 0.56 % and 4.0 s in every other stage), but one case is one case.
- It relies on the load generator keeping a fixed number of requests in flight, so that an idle
  GPU always means lost time. Under load with gaps between arrivals, an idle GPU is normal, and
  the rule would need to know whether requests were waiting.
- It samples every 0.5 s and ignores spans under 2 s.

## The shorter stalls in the published cluster numbers

Applied to every recorded stage, the rule finds (§6):

| Where | Timed seconds | Idle spans | Longest | Status lines late |
|---|---|---|---|---|
| AWS, one user per machine, 12 stages | 25,085 | 0 | | 0 |
| Shared cluster, the 12 stages in the summary | 9,839 | 10 | 4.0 s | 0 |
| The stage of this review | 307 | 12 | 14.5 s | 8 |

The ten spans in the summary's stages are 2.5 to 4 s long, on all three cluster cards. They are
not the same thing as the stalls of this review:

- **The front process was on time.** No status line is late around any of them.
- **They do not depend on the log's location.** Seven of the ten are in the A40 job, which ran
  the code version that keeps the log on local storage (`30c8e5d`, recorded by the job).
- **They do not depend on vLLM.** Three of the ten are in stages served by the Transformers
  baseline, a different server program.
- **They do not happen on AWS**, in two and a half times as many timed seconds.

That points at the shared machine and away from the server software, and it is as far as the
records go. Explanation F above is the natural candidate and has no data for or against it.

**Effect on the published numbers.** Each span makes one of a cell's three repeats slower. The
published mean of the ten affected cells is 0.8 to 6.0 % lower than the mean of their two
undisturbed repeats (§6, last column). The numbers have been left as they are: the README already
says that repeats on the cluster agree less well than on AWS, a shared machine does behave like
this, and removing repeats after looking at them would be choosing the data. What changes with
this review is that the cause of that spread is now located: short stalls with an idle GPU, not
the cards.
