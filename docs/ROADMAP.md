# Where this project is going

Written 2026-12-09; the statuses are those of 2027-01-01. This page says what the project is meant to become, what order the work
comes in, and how far each part really is. The status words are strict:

- **measured**: run on real GPUs, results are in this repository.
- **stand-in only**: written and tested against a small program that behaves like an AI server
  (`gpubench/stub_server.py`), on a laptop. Not yet run on a GPU.
- **prepared**: code and plan exist, nothing has run.
- **planned**: on the list, nothing written.

## What the project is meant to be

1. **A long-term project for learning by measuring.** How GPUs and large language models behave
   when you train, shrink, serve and operate them, added one module at a time over months. It is
   not finished and is not meant to be finished soon.
2. **Understandable without a GPU background.** Every module gets a page that a reader who has
   never used a GPU can follow: one idea per page, the conclusion first, interactive where that
   helps. The pages are static files in `docs/`, published with GitHub Pages, and can be embedded
   in another website.
3. **Only what was measured.** Pages and tables use measured cells only and say "not measured"
   where there is no number. Nothing is extrapolated.
4. **No claim before the thing exists.** The README, the pages and the project's title describe a
   capability only after it is in the repository and has run. What has run only against the
   stand-in server is labelled that way.
5. **Reproducible by someone else.** Pinned versions, raw records in the repository, tests for the
   code that produces every number, and a written plan with a cost estimate before each run.
6. **Cheap and patient.** New runs go to a shared research cluster and wait in its queue. No cloud
   money is being spent at the moment. A result that takes a week to arrive is fine.

## Two lines of work

### Line A: keeping an inference server running (the current main line)

The benchmark showed how fast a server is when everything works. This line asks what happens when
it does not: can you see it, how fast is it noticed, how long until people get answers again, and
how many servers does a promised waiting time need.

| # | Part | Status | Where |
|---|---|---|---|
| A1 | **Incident reviews** of the two things that went wrong during the benchmark: a job that measured somebody else's server, and a server that stalled for up to 14.5 s while its GPU sat idle | done, from recorded data | [`incidents/`](../incidents/) |
| A2 | **Open-loop load**: requests arrive at a set rate whether or not the server keeps up, so waiting time cannot hide | stand-in, one real run (A5), and the sweeps of two cards (A8) | `gpubench/openloop.py` |
| A3 | **Observability**: a collector for the server's own metrics and the GPU's, twelve alert rules with test cases, and written objectives for what "working" means. Prometheus' own test tool agrees with the rule evaluator in all 33 cases | stand-in, a replay of one real recording, and one real run (A5) in which one rule of twelve fired | [`observability/`](../observability/), [page](https://ddaniel-code.github.io/Gpu-inference-bench/watch.html) |
| A4 | **Fault injection and recovery**: break the server on purpose in five ways, several times each; time to notice and time to recover as distributions; recovery is declared only after real requests are answered | stand-in for all five; three of them in one real run (A5) | [`reliability/`](../reliability/), [page](https://ddaniel-code.github.io/Gpu-inference-bench/drills.html) |
| A5 | **One real run of A2 to A4 on one GPU**: a real vLLM server, real load, Prometheus inside the job, the same faults | measured once, on an A40 on 2026-12-10: one session and five drills | [`results/reliability/`](../results/reliability/README.md#a40-one-run-on-a-real-server) |
| A6 | **GPU health**: what a job can read about its card and node without administrator rights (firmware, PCIe link, memory error counts, temperature, power limits, kernel log), and which of it is worth watching | one look taken (an idle A40 node, 2026-12-12): [what was readable](../results/reliability/README.md#what-a-job-can-read-about-its-hardware-one-look); nothing is built on it yet | `cluster/slurm/probe_hardware.sh` |
| A7 | **Runbooks**: for each fault in A4, what to check and what to do, written from what the real run shows | planned; the real run it was waiting for (A5) is done | |
| A8 | **Capacity planning to a promise**: given a waiting time that is promised and a number of users, how many cards of which kind, from open-loop measurements and not from peak throughput | run on two cards: an A40 keeps the promise at 10.07 requests a second and breaks it at 11.72 (2026-12-16), an A100 at 26.12 and 30.32 (2026-12-17); one request shape, one run per rate; published as a page. H200 not swept, several cards together not measured | [`capacity/`](../capacity/), [records](../results/capacity/README.md), [page](https://ddaniel-code.github.io/Gpu-inference-bench/capacity.html) |
| A9 | **More than one server**, and failures that involve more than one | later | |
| A10 | **An AI assistant for operations**: does a language model, given the records of an incident, find the cause that the review found | later | |

After A5 the choice was between A8 (capacity planning) and B2 (fine-tuning): B2 came first, then A8, whose first two cards and page are done. After those came B3 (compression) and B4 (model size).

**Deliberately not planned for now:** Kubernetes, more GPU types only to make the table longer.

### Line B: the life of a model (measurement modules)

The [map on the front page](https://ddaniel-code.github.io/Gpu-inference-bench/#map) shows these
as four steps; a step lights up when its results are in the repository
(`configs/roadmap.yaml`). Model size is not one of the four steps; the map lists it below them, as
"also measured", with a link to its page.

| # | Module | Status | Where |
|---|---|---|---|
| B1 | **Serve**: speed, waiting time, memory and cost per token for 7B-8B models on six GPUs, two serving engines | measured | [README](../README.md), [plan](PLAN.md) |
| B2 | **Fine-tune**: the same 7B model trained three ways (LoRA, QLoRA, all weights) on three cards: time per step, memory, what does not fit, and how training compares with serving | measured on all three cards, one run each, and published as a page; the comparison with serving is not made | [plan](PLAN_FINETUNE.md), [records](../results/raw_finetune/README.md), `gpubench/finetune.py`, [page](https://ddaniel-code.github.io/Gpu-inference-bench/tune.html) |
| B3 | **Compress**: 4-bit and 8-bit versions of the same model: speed, memory, and whether the answers get worse on the same 450 questions | measured on two cards (A40, A100), one run each, one way of compressing (GPTQ), and published as a page | [plan](PLAN_COMPRESS.md), [records](../results/raw_compress/README.md), `gpubench/compress.py`, `configs/plan_compress.yaml`, [page](https://ddaniel-code.github.io/Gpu-inference-bench/compress.html) |
| B4 | **Model size**: the same family from 0.5 to 32 billion parameters: which card holds which size, memory, speed, right answers | measured in all three parts, one run per card: 0.5B to 14B with 16-bit weights and 7B to 32B with 4-bit weights on an A40 and an A100, and 7B, 14B and 32B with 16-bit weights on an H200; published as a [page](https://ddaniel-code.github.io/Gpu-inference-bench/size.html) | [plan](PLAN_SIZE.md), [records](../results/raw_size/README.md), `gpubench/size.py`, `configs/plan_size.yaml` |
| B5 | **Train from scratch**: a small GPT, timed on each card | measured in all four parts, each in one run: the same run on an A40, an A100 and an H200, a second time on the A40, and once with 32-bit arithmetic on the A40 | [plan](PLAN_TRAIN.md), [records](../results/raw_train/README.md), [page](https://ddaniel-code.github.io/Gpu-inference-bench/train.html), `gpubench/train.py`, `gpubench/train_run.py`, `configs/plan_train.yaml` |
| B6 | **Reinforcement learning workloads** | planned | |
| B7 | **More than one GPU at a time** | planned | [plan](PLAN_MULTIGPU.md): written, not approved, nothing run |

### The pages

| Page | Status |
|---|---|
| [How much the GPU matters](https://ddaniel-code.github.io/Gpu-inference-bench/): the token race, why sharing a card makes tokens cheaper, memory, a card picker, the map, a glossary | published, from measured data |
| [What it looks like when a GPU server stalls](https://ddaniel-code.github.io/Gpu-inference-bench/watch.html) | published; the recording is real, the alert is replayed over it |
| [Breaking a server on purpose](https://ddaniel-code.github.io/Gpu-inference-bench/drills.html) | published; it shows the stand-in server and says so, and names the one real run |
| [Teaching a finished model something new](https://ddaniel-code.github.io/Gpu-inference-bench/tune.html): three ways of fine-tuning, what fits on which card, how fast it trains | published, from measured data; one run per card, and it says that only the cost of a step was measured |
| [How many GPUs does a promise need?](https://ddaniel-code.github.io/Gpu-inference-bench/capacity.html): a promise about waiting time, the load at which one card breaks it, a slider for the number of cards, why peak speed is the wrong number to divide by | published, from measured data on an A40 and an A100; one run per step, and it says that the number of cards is arithmetic, not a measurement of several cards |
| [The same model with fewer bits](https://ddaniel-code.github.io/Gpu-inference-bench/compress.html): three sizes of one model, where the saved memory goes, when it writes faster, whether the answers get worse, and what was expected beforehand | published, from measured data on an A40 and an A100; one run per card and one way of compressing, and it says that no loss of right answers is not the same as no change |
| [A smaller or a larger model](https://ddaniel-code.github.io/Gpu-inference-bench/size.html): one family in five sizes, which card holds which size, how much slower a larger one writes, whether it answers more questions right, and what was expected beforehand | published, from measured data on an A40, an A100 and an H200; one run per card, one family of models, and it says which comparisons were not planned |
| [Training a small model from scratch](https://ddaniel-code.github.io/Gpu-inference-bench/train.html): the same run on three cards, what the card changes and what it does not, what made a step fast, and what was expected beforehand | published, from measured data on an A40, an A100 and an H200; one run of each kind, and it says that one repeat cannot tell a difference between cards from chance. It is the first page in a plainer layout of its own; the other pages are unchanged |
| Open-loop load: what a queue looks like when requests do not wait for the server | planned, with A5's data |
| One page for each new module in line B | with the module |

## What shapes the plan

- **No administrator rights where the GPUs are.** The cluster gives no root, no Docker and no
  Kubernetes; jobs have a time limit; the compute nodes cannot be reached from outside. So
  everything runs as a normal user inside one batch job, and a dashboard is published as a
  recording that the page replays, not as a service that stays online.
- **Everything is built against the stand-in server first.** GPU time is spent only on confirming
  what already works without one. That is why several parts above say "stand-in only" while their
  tests are complete.
- **The queue sets the pace.** Parts that need a GPU are done when the cluster gets to them.

## How this page is kept

A status changes here in the same commit that puts the results into the repository, not before.
