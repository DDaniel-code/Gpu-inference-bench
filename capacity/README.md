# capacity/

How many requests a second can one card answer while a stated promise about waiting time is kept,
and how many cards does a given demand then need?

The usual shortcut is to divide the demand by a card's peak throughput. Peak throughput is measured
with the card kept full: the callers wait for as long as it takes, and that wait is not part of the
number. Here the load arrives at fixed times whether or not the server keeps up
(`gpubench/openloop.py`), the wait is counted from the moment a request was due, and a rate counts
only if the promise was kept at it.

Status: checked against the stub server (`gpubench/stub_server.py`), whose limit is known, and run
once on a real one. With Qwen2.5-7B on vLLM, short questions and answers of 128 tokens, **one A40
kept the promise at 10.07 requests a second and broke it at 11.72**
([records](../results/capacity/README.md#a40-the-sweep-of-a-real-card)). No other card and no other
request shape has been swept.

| File | What it does |
|---|---|
| `promise.yaml` | The promise: first token within 2 s and whole answer within 10 s for 95 % of the requests, at most 1 % unanswered. For one shape of request (a short question, an answer of 128 tokens). Starting values chosen here, not taken from a real service. |
| `plan.py` | Judges open-loop runs against the promise, finds the kept rate and the broke rate, and counts cards for a demand. Also reads the peak-throughput rate from the closed-loop table, for comparison. |
| `sweep.py` | Starts one server and runs open-loop load at rising rates until the promise has broken at two rates in a row. |

```bash
python -m capacity.sweep --out sweep/ --rates 6,10,14,18,22,26,30 --seconds 20     # stub server, no GPU
python -m capacity.plan --runs sweep/rate-* --demand 40 --spare 1                  # cards for 40 requests a second
```

On a cluster: `cluster/slurm/job_capacity.sbatch` (one GPU, one vLLM server, one sweep;
[how to submit it](../cluster/slurm/README.md#the-capacity-sweep)).

## How a run is judged

A run is one rate for a fixed time, with Poisson arrivals. It **keeps the promise** when all of
this holds:

- at most 1 % of the requests got no answer (error, timeout, or turned away by the client's limit);
- at least 95 % got their first token within 2 s, and at least 95 % their whole answer within 10 s.
  A request without an answer counts as late;
- the same two conditions hold for the requests due in the **last third** of the run;
- the server was **not falling behind**: the median answer of the last third took at most 1.5
  times as long as that of the first third.

The last two exist because of how overload looks. Above its limit a server's queue grows for as
long as the load lasts. A run that is short enough ends before any wait has passed the promise,
and its totals look fine. On the stub, whose limit is 20 requests a second by construction, a
20-second run at 21.3 answered every request within the promised times, and its answers at the end
took 2.6 times as long as at the start: it is counted as broken. The limit of 1.5 is a choice; the
real runs that kept the promise are between 0.86 and 0.99, and the first one that did not is at 1.87.

## From runs to cards

- **Kept rate**: the highest measured rate that kept the promise, with every lower measured rate
  keeping it too. **Broke rate**: the lowest that did not. The true limit is between them. Nothing
  is interpolated, and rates are the measured ones (requests that were due over the seconds they
  were due in), not the ones asked for.
- **Cards** = demand / kept rate, rounded up, plus spare cards. One spare is the default: in the
  drills on a real server a restart took 95 to 117 s
  ([records](../results/reliability/README.md#a40-one-run-on-a-real-server)), and for that time the
  other cards carry the load.
- If no broke rate was reached, the kept rate is only a lower bound and the plan says so. If no
  rate kept the promise, there is no plan.

## What exists

- [`results/capacity/stub/`](../results/capacity/stub/report.md): a sweep of the stub. Kept at
  16.85 requests a second, broken at 21.30; the stub's limit of 20 lies between, which is the check
  that the method finds a limit where one is known.
- [`results/capacity/a40/`](../results/capacity/a40/report.md): a sweep of a real card. Kept at
  10.07, broken at 11.72.
- [`results/capacity/a40-two-rates/`](../results/capacity/a40-two-rates/report.md): the two loads
  of the reliability run on an A40 (2.03 and 7.93 requests a second, 150 s each), judged before the
  sweep existed. Both kept the promise, which fits the sweep.

For 40 requests a second of this shape, the sweep gives 4 A40 cards and one spare. The four would
run at 99 % of the kept rate, so a demand that is only roughly known needs more.

For comparison, the closed-loop table gives the same card a peak of 10.26 requests a second for the
same request, with 64 requests kept in flight. Here that shortcut lands close to the kept rate. It
could not have said so by itself: in that cell the first token's 95th percentile was 2.27 s, over
the promise; at 10.07 requests a second arriving at their own times it was 0.29 s. Nor is 10.26 the most the card can do: under the overload of 14.62 it finished 12.3 requests
a second, nearly all of them too late.

## What is not here

- Any card but the A40, and any repeat of its sweep: one run per rate.
- More than one shape of request. Longer questions or answers need their own sweeps.
- More than one card behind a balancer. The count assumes that requests spread evenly over the
  cards, which nothing here has measured.
- A price. Only the three rented cards have one (`configs/pricing.yaml`), and none of them has an
  open-loop run.
- Bursts. Arrivals are Poisson at a constant rate; `gpubench/arrivals.py` can make bursts, the
  sweep does not use them.
