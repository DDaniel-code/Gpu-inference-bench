# More than one GPU at a time: plan and cost estimate (written 2027-01-01, before any job)

**Question.** What do a second, a third and a fourth card of one node buy, in speed and in
allocation, and when do they buy nothing?

Status: **nothing is approved, nothing is submitted, nothing has run.** The plan needs no download:
every model and the training text it uses are on the cluster from earlier modules. Each part below
is decided separately. The roadmap keeps this module as "planned" until something has run.

## The gaps this closes

Three earlier modules end at one card and say so:

- **Training.** The [fine-tuning plan](PLAN_FINETUNE.md) and the [training plan](PLAN_TRAIN.md)
  both list "one GPU" among their limits, and the training plan names this module for the rest.
- **Capacity.** The [capacity page](https://ddaniel-code.github.io/Gpu-inference-bench/capacity.html)
  says that its number of cards is arithmetic on one card's measurement and not a measurement of
  several cards. Nobody has checked that two cards keep the promise at twice the load.
- **Model size.** The [size records](../results/raw_size/README.md) say that the 32B model with
  16-bit weights fits only on the H200. That is true of one card. Whether two or four smaller
  cards hold it together, and how fast, is not measured.

One card can be short of two different things, and several cards help in different ways:

| A card is short of | What several cards do | Part |
|---|---|---|
| time: the run fits, and should be over sooner | each card does a share of every training step | a |
| memory: the model does not fit | the model is cut across the cards | b |
| throughput: more requests arrive than one card answers in time | each card holds a copy of the model | c |

## Three parts and a trial, to be decided one by one

| Part | What | Jobs in the recommendation | Expected | At the time limits |
|---|---|---|---|---|
| **0** | The trial: a few steps of everything on two A40s, and what only a job can read | one 2-card job | 0.20 SU | 0.50 SU |
| **a** | The training run of the train module on 1, 2 and 4 cards | a 2-card and a 4-card A40 job | 1.86 SU | 4.25 SU |
| **b** | The 32B model with 16-bit weights on 2 and on 4 A40s | a 2-card and a 4-card A40 job | 2.10 SU | 6.50 SU |
| **c** | Two copies of the 7B model on two A40s, under rising load | one 2-card A40 job | 0.57 SU | 1.25 SU |
| | **The recommendation** | 6 jobs | **4.73 SU** | **12.50 SU** |

**Recommended: all three parts, on A40s, with the trial first.** The three parts answer three
different questions, each closes one of the gaps above, and together they are expected to cost
less than one hour of four H200s. Not recommended, but worked out so that they can be added
(see "Time and allocation estimate"): part c with four cards, and parts a and b on two A100s.
Left out altogether: several H200s, and anything on more than one node.

- **The trial comes first and the other jobs wait for it.** It is the cheapest job that holds two
  cards. It runs a few steps of every part, so that a mistake in the code costs minutes of it and
  not a whole job, and it reads what cannot be read from a login node: what the cards are
  connected by, and what a job with two cards is charged. Nothing of the trial is a measurement.
- **Part a is the one with the least certain outcome.** The model is small, and the honest
  expectation is that four cards are between one and three times as fast as one, for four times
  the charge (see "Is the model large enough").
- **Part b is the one whose answer could change a conclusion already published**: "fits only on
  the H200".
- **Part c is expected to confirm the capacity page's arithmetic.** It is cheap, and a
  confirmation is what that page lacks.

## What a job with several cards is charged

Read from the partitions' settings on 2027-01-01 (`scontrol show partition`, `scontrol show
config`): each partition gives a weight to a core, to a GiB of memory and to a card, and a job is
charged **the largest of the three products** per hour, not their sum. A job that asks for two
cards is charged for two cards for every minute it holds them, whether both are busy or not.

| Partition | Card | Nodes | Cards on a node | One card, SU an hour | 2 cards | 4 cards | Cores and memory that come with a card |
|---|---|---|---|---|---|---|---|
| `gpuA40x4` | A40 | 98 | 4 | 0.5 | 1 | 2 | 16 cores, 62.5 GiB |
| `gpuA100x4` | A100 | 99 | 4 | 1 | 2 | 4 | 16 cores, 62.5 GiB |
| `gpuA100x8` | A100 | 6 | 8 | 1.5 | 3 | 6 | 16 cores, 250 GiB |
| `gpuH200x8` | H200 | 8 | 8 | 3 | 6 | 12 | 12 cores, 250 GiB |
| `gpuH200x8-interactive` | H200 | 8 | 8 | 6 | 12 | 24 | 12 cores, 250 GiB |

From `python -m gpubench.multigpu --show`.

- **Every job of this plan asks for 8 cores and 56 GiB of memory per card**, under
  what comes with a card in every partition, so the charge is the cards'. A 2-card A40 job that
  asked for 40 cores would be charged as two and a half cards.
- **The largest request on one node** is the node's cards: 4 in `gpuA40x4` and `gpuA100x4`, 8 in
  `gpuA100x8` and `gpuH200x8`. The settings show no lower limit per user or per job. A job may
  take several nodes in the A40 and A100 partitions; this plan asks for one node in every job.
- **`gpuA100x8` is not used.** A card costs one and a half times what the same card costs in
  `gpuA100x4`, and there are six such nodes.
- **To confirm before the other jobs run:** the charge that the cluster's accounting states for
  the trial. It should be 1 SU an hour. Earlier one-card jobs were charged for the
  card only, which agrees with the rule. If the trial is charged more, the other jobs are not
  started and the question comes back.

## Part a: one training run on 1, 2 and 4 cards

The run is the train module's: the same text in the same order, the same tokenizer, the same
first weights, the same model code, optimizer, 12,000 steps and evaluations. On one A40 it took
23.3 minutes of training at 281 thousand tokens a second, and ended at a held-out
loss of 1.4160.

**How the cards work together.** One process per card, with PyTorch's `DistributedDataParallel`:
every card holds the whole model, computes the gradient for its share of the step, the gradients
are averaged over the cards, and every card makes the same update. This is the usual way to train
on several cards of one node. The code around it is written for this repository.

### The decision: the same step split over the cards, or a step for every card

| | The step of 64 sequences is split | Every card gets 64 sequences |
|---|---|---|
| Sequences in a step, on 1 / 2 / 4 cards | 64 / 64 / 64 | 64 / 128 / 256 |
| The training | the same as on one card: the same pieces of text in every step, the same 12,000 updates | a different one: the same text is used up in a half or a quarter of the updates |
| The result can be checked against | the one-card run's loss, step by step | nothing that has been measured |
| What it asks of the cards | the most: each card's share is small, so the time spent exchanging gradients weighs more | less: each card works as long as before between two exchanges |
| What it answers | the same work, how much sooner | more text a second, for a run that is not the one measured |

**Proposed: the main run splits the step.** The average of the gradients of equal shares is the
gradient of the whole step, so the same model should come out, and "faster" then has a plain
meaning: the same loss after the same steps, in less time. The other choice is not left out: it
is measured as **timed pieces** of 100 steps, which say what a step costs when every card
has 64 or 256 sequences to itself. What is not done is a whole run with a larger
step. Its loss would depend on a learning rate that would have to be chosen again for the larger
step, and this plan tunes nothing.

### Is the model large enough

Said before anything runs: **for this model and this step, several cards are expected to show
mostly the cost of working together.** The reasoning, which the timed pieces test:

- On one A40 a step of 64 sequences takes 114 ms. A card's share is smaller when
  the step is split, and a small share uses a card worse: the train module measured a step of 16
  sequences at 33 ms, 0.85 of the speed in tokens.
- After every step each card sends and receives one gradient: 119 MB in 32-bit
  numbers. How long that takes on these nodes has not been measured. At the speeds such links
  usually reach it is some tens of milliseconds, the same order as the share's own 33 ms.
- On a faster card the share takes less time and the exchange does not, so the second card buys
  less there. That is why the optional A100 job exists, and why the H200 is not in this part.

**A larger model alone is not expected to change this.** The work of a step grows with the number
of weights times the number of tokens; the gradient to exchange grows with the number of weights.
Their ratio depends on the tokens each card reads in a step, not on the size of the model. So the
plan does not train a larger model. It **times one** for 100 steps in the same jobs:

| | The model of the train module | The larger model |
|---|---|---|
| Layers, width, heads | 8, 512, 8 | 12, 768, 12 |
| All weights | 29,676,544 | 91,740,672 |
| One gradient in 32-bit numbers, MB | 119 | 367 |
| Used for | the main run and the timed pieces | timed pieces only |

From `python -m gpubench.multigpu --show`. If the argument is right, the larger model gains about
as much from a second card as the small one at the same split, and what helps is a larger step.
If the larger model gains clearly more, a full run of it would be the next step: about three
times the work of this run for a step, and a plan of its own.

What this part therefore shows: what exchanging gradients costs on these nodes against a step of
a known size, whether a split run is the same training, and what the whole job costs. What it
does not show: how a model that fills its cards behaves, and anything about models too large for
one card's memory in training.

### The timed pieces

Each starts from the same first weights and reads the same first pieces of text: 20 untimed
steps, then 100 timed ones, as in the train module.

| Model | Code | Cards | Sequences on each card | Sequences in the step | In the 2-card job | In the 4-card job |
|---|---|---|---|---|---|---|
| small | one card, as in the train module | 1 | 64 | 64 | yes | yes |
| small | one card, as in the train module | 1 | 32 | 32 | yes | yes |
| small | one card, as in the train module | 1 | 16 | 16 |  | yes |
| small | several cards | 1 | 64 | 64 | yes | yes |
| small | several cards | 2 | 32 | 64 | yes | yes |
| small | several cards | 4 | 16 | 64 |  | yes |
| small | several cards | 2 | 64 | 128 | yes | yes |
| small | several cards | 4 | 64 | 256 |  | yes |
| small | several cards | 4 | 256 | 1024 |  | yes |
| larger | one card, as in the train module | 1 | 64 | 64 | yes | yes |
| larger | one card, as in the train module | 1 | 32 | 32 | yes | yes |
| larger | one card, as in the train module | 1 | 16 | 16 |  | yes |
| larger | several cards | 2 | 32 | 64 | yes | yes |
| larger | several cards | 4 | 16 | 64 |  | yes |
| larger | several cards | 4 | 64 | 256 |  | yes |
| small | several cards | 2 | 256 | 512 | yes |  |
| larger | several cards | 2 | 64 | 128 | yes |  |

From `python -m gpubench.multigpu --show`. Why each kind is there:

- **One card with the plain code, at 64, 32 and 16 sequences**: what a card does alone with a
  share of that size. Without it, "two cards are 1.5 times as fast" could not be divided into "a
  small share uses the card worse" and "the cards wait for each other".
- **One card through the code for several cards**: what the machinery costs when there is nobody
  to exchange with.
- **The step split over 2 and over 4 cards**: the setting of the main run.
- **64 sequences on every card, and 256 on every card**: the other choice of the decision above.
- **The 2-card pieces are in both jobs.** They run on different nodes on different days, which
  gives one repeat of those cells at no extra job.

### What "the same result" means

Checked by checksum, as in the train module, and now against its records: the token file, the
order of the text and the first weights are bit for bit those of the one-card runs. The pieces of
text of a step are dealt to the cards in the one-card run's order (`shares` in
`gpubench/multigpu.py`), so every step reads exactly what it read on one card.

Not the same: the arithmetic. The sum over a step is taken in another order, and the train module
found that even one card does not repeat itself exactly: two runs on one A40 ended 0.0006 apart
and the three cards within 0.0017 of each other. So:

1. before any training, the gradient of the first step is computed both ways in 32-bit arithmetic,
   on all cards and on one, and the two differ by less than one ten-thousandth of its size;
2. the loss of the first step is 9.05 to 9.07 (one card: 9.0612);
3. the held-out loss after the last step is within 0.02 of the one-card run on the same
   kind of card, which is what the train module allowed between two runs on one card. Expected:
   within 0.005;
4. every loss level is first reached at the same evaluation as on one card, or at the neighbouring
   one;
5. at every evaluation the weights are the same on every card of the job, by checksum.

The evaluations run on the first card only, with the code and the held-out tokens of the one-card
run, while the other cards wait. That waiting is charged, and it is one reason why a whole job
gains less than a step does. Both are reported.

## Part b: one model that no single card holds

The 32B model with 16-bit weights takes 61.04 GiB. An A40 or an A100 holds the 4-bit version of
it (18.14 GiB) and not this one. The serving program can cut a model across the cards of a node
(`--tensor-parallel-size`): every layer is divided, each card holds a share of the weights and of
every conversation's memory, and the cards exchange results inside every layer.

The room this should leave, worked out the way the size module worked out one card and got within
1 % of what the servers then reported. The low figure assumes that every card keeps twice as much
for itself as a card with a whole model did:

| Cards | Budget on a card, GiB | Weights on a card, GiB | Room for conversations, tokens | Long conversations at once | Requests of the full 10,240 tokens that fit |
|---|---|---|---|---|---|
| 2 x A40 | 39.98 | 30.51 | 46,450 to 61,994 | 7 to 9 | 4 to 6 |
| 4 x A40 | 39.98 | 15.26 | 342,877 to 373,966 | 53 to 58 | 33 to 36 |
| 2 x A100 | 35.54 | 30.51 | 10,246 to 25,706 | 1 to 4 | 1 to 2 |
| 4 x A100 | 35.54 | 15.26 | 270,470 to 301,390 | 42 to 47 | 26 to 29 |
| measured: one H200, 16-bit | 125.82 | 61.04 | 248,832 | 38 | 24 |
| measured: one A40, 4-bit | 39.98 | 18.14 | 80,896 | 12 | 7 |

From `python -m gpubench.multigpu --show`.

- **Two A40s should hold the model with little room**: fewer long conversations at once than the
  4-bit version has on one A40.
- **Four A40s should have more room than the H200**, at two thirds of its charge per hour.
- **Two A100s are on the edge.** At the low figure the room is a few tokens more than the longest
  request the server is told to accept, and a server with less room than that does not start.
  This is why two A100s are an optional job and not in the recommendation.

What a token costs in allocation, from the records, and the speed several A40s would need:

| Measured, 64 short requests at once | Output tokens a second | SU an hour | SU for a million tokens |
|---|---|---|---|
| one H200, 16-bit | 1,901 | 3 | 0.44 |
| the same in the partition where H200 jobs have started | 1,901 | 6 | 0.88 |
| one A40, 4-bit | 440 | 0.5 | 0.32 |
| one A100, 4-bit | 811 | 1 | 0.34 |
| **2 A40s, 16-bit: not measured** | as cheap a token as the H200 from 634; as the 4-bit model on one A40 from 880 | 1 | |
| **4 A40s, 16-bit: not measured** | as cheap a token as the H200 from 1,267; as the 4-bit model on one A40 from 1,761 | 2 | |

From `python -m gpubench.multigpu --show`. **This table is the test for "buys nothing" in part
b.** Two A40s that write fewer than 634 tokens a second with 64 requests at once give a
dearer token than the H200 that is already measured, and the 4-bit model on one A40 gives a
cheaper token than the H200 today. What the cut model would then buy is only 16-bit weights
without an H200, which waited two days in the queue in the size module.

**What runs.** In the 2-card job, in this order:

1. the server on two cards, and how long it takes to answer;
2. the 450 questions of the size module, once, before any speed is measured. They are
   the check that the cut model is the same model: the H200 answered 414 right;
3. the seven cells of the size module's H200 plan (short prompts with 1, 4, 16, 32, 64 requests at
   once, long prompts with 1 and 16), unchanged, so that every cell can be set against the H200
   and against the 4-bit version;
4. the 4-bit version on one of the two cards, three cells (short/1, short/16, short/64): the same node and
   hour as the numbers it is compared with. The other card is idle and charged;
5. the other way of splitting, three cells: the layers in a row on the two cards
   (`--pipeline-parallel-size`), where results cross from one card to the other once per token and
   not inside every layer. The serving program's documentation recommends it for cards without a
   fast link between them. It runs only if the installed version has the setting and 40
   minutes of the job are left.

In the 4-card job: steps 1 to 3 on four cards, then three cells on two of the four, so that two
and four cards are compared on one node in one hour.

## Part c: several copies of one model

The capacity module raised the load on one card until a promise about waiting broke: on the A40
it was kept at 10 requests a second and broken at 12. Its page then divides a demand
by that limit to get a number of cards.

Here two A40s of one node each run a server with the 7B model, and the load program of the
capacity module sends the requests to them in turn. The promise and the shape of a request are
unchanged.

1. **One card first**, at 8, 10, 12 requests a second: the yardstick from this node and this
   hour. The other server is idle.
2. **Two cards**, at 16, 18, 20, 22, 24, 28: twice the one-card rates, and one step between them.

A sweep stops when two rates in a row have broken the promise, as before. The optional 4-card job
does the same with four copies at 32, 36, 40, 44, 48, 56.

**The capacity page's arithmetic holds if the two cards keep the promise at twice the rate at
which one of them kept it in the same job.** It could fail in either direction. Two servers share
the node's processors, memory and disk, which could cost something. And a card that gets every
second request sees a more regular stream than a card that gets all of them, which could let it
keep the promise a little further.

## What is varied and what is held fixed

| | Varied | Held fixed |
|---|---|---|
| a | the number of cards (1, 2, 4); in the timed pieces also the sequences per card and the model size | text, order, tokenizer, first weights, optimizer, steps, precision, compiling, software; the kind of card within a job |
| b | the number of cards (2, 4); the way of cutting, in one stage | the model and its revision, the server's settings but for the cut, the prompts, the cells, the questions |
| c | the number of copies (1, 2; optional 4) and the rate | the model, the promise, the shape of a request, the seconds per rate |

Left out, and why:

- **Cards of different kinds in one job.** A node has one kind.
- **Three cards.** The 2- and 4-card jobs say what the third would; in part b the serving program
  needs a number of cards that divides the model's attention heads (40: two and four do, three
  does not).
- **More than one node.** The cards of one node talk over the node's own board. Between nodes it
  is a network, a different thing to measure, and on the roadmap as a later item.
- **A whole training run with a larger step, or of a larger model.** See part a.
- **Fine-tuning a 7B model on several cards.** It would need the fine-tuning module's code made
  to work on several cards for a measurement of 20 steps; the training run has a loss to check
  against.
- **Other ways to share a step** (one process driving all cards, exchanging less often,
  compressing gradients) and **other ways to share load** (at random, to the least busy copy, a
  balancer process in between). One way each.

## What is recorded

- **Speed**: tokens a second for every timed piece and for the main run (a); output tokens a
  second and the wait for the first token in every cell (b); the share of requests answered in
  time at every rate (c).
- **Efficiency against one card**: the speed on n cards divided by n times the speed of one card
  *of the same job*. For part a twice: against one card with the whole step, which is what a user
  gets, and against one card with a share of the same size, which isolates the exchange. Part b
  has no one-card speed of the same model, so it is set against the 4-bit version on one card and
  against the H200.
- **Time and allocation for the same work**: minutes and SU from the start of the job to the end
  of the main run (a); SU for a million output tokens in every cell (b); cards needed for a rate
  (c). And for every job what the cluster's accounting charged.
- **Each card by itself**: how busy it was, its memory, power and temperature, sampled as in the
  other modules, with the card's index. In part a also the seconds each process spent computing
  and the seconds it spent waiting for the others.
- **What the cards are connected by, as far as a job can read it**: the driver's own table of
  connections between the cards (`nvidia-smi topo -m`), whether it reports direct links between
  them, the width and speed of each card's link to the board, which processor socket each card
  hangs on and which cores the job was given. The existing `cluster/slurm/probe_hardware.sh`
  reads most of this. Serial numbers and node names stay out of the repository.
- **Start-up**: seconds from the start of the job to the first training step or the first answer,
  for every number of cards: unpacking, importing, starting the processes, compiling in each of
  them, loading the weights onto each card.
- **For checking**: the checksums named above, the package list, the driver, the server's own log.

## What is expected, so that the result can be compared with it

Also in the plan file; the report will print each range next to what was measured.

Part a, on A40s. "One card" is one card of the same job with the whole step of 64 sequences.

| | Expected |
|---|---|
| One card through the several-card code against the plain code, times as fast | 0.9 to 1.02 |
| One card with 32 sequences a step against 64, in tokens a second | 0.85 to 0.99 |
| One card with 16 sequences a step against 64 (the train module measured 0.85) | 0.8 to 0.9 |
| The step of 64 split over 2 cards against one card, times as fast | 1.2 to 1.8 |
| The step of 64 split over 4 cards against one card, times as fast | 1.2 to 2.8 |
| 2 cards with 64 sequences each against one card, in tokens a second | 1.5 to 1.95 |
| 4 cards with 64 sequences each against one card, in tokens a second | 2.6 to 3.8 |
| 4 cards with 256 sequences each against one card with 64, in tokens a second | 3.4 to 4.3 |
| Efficiency of the larger model minus that of the small one, same split | -0.15 to 0.15 |
| Allocation for the main run on 2 cards against one card | 1.1 to 1.7 |
| Allocation for the main run on 4 cards against one card | 1.4 to 3.4 |
| Loss at the first step (one card: 9.0612) | 9.05 to 9.07 |
| Held-out loss after the last step, difference from the one-card run | 0 to 0.005 |
| Each of 2 cards busy during the main run, % of the time | 60 to 98 |
| Each of 4 cards busy during the main run, % of the time | 40 to 95 |

Part b. Speeds are output tokens a second, against the size module's records.

| | Expected |
|---|---|
| Weights on each of 2 cards, GiB | 30.3 to 31.5 |
| Room for conversations on 2 A40s, tokens | 44,000 to 64,000 |
| Room for conversations on 4 A40s, tokens | 330,000 to 380,000 |
| Right answers of 450 (one H200: 414) | 406 to 422 |
| Answers with the same letter as on the H200, of 450 | 435 to 450 |
| Seconds until the server on 2 cards answers (one H200: 82) | 90 to 600 |
| 2 A40s against the 4-bit model on one A40, one short request at a time | 0.6 to 1.5 |
| 2 A40s against the 4-bit model on one A40, 64 short requests at once | 0.8 to 2 |
| 2 A40s against one H200, one short request at a time | 0.3 to 0.8 |
| 2 A40s against one H200, 64 short requests at once | 0.18 to 0.46 |
| 4 A40s against 2 A40s, one short request at a time | 0.7 to 1.3 |
| 4 A40s against 2 A40s, 64 short requests at once | 0.9 to 1.9 |
| The other way of splitting against the first, 2 A40s, 64 short requests at once | 0.5 to 1.6 |

Part c. The rate is the highest one at which the promise was kept.

| | Expected |
|---|---|
| One card of the job: highest rate kept, requests a second (recorded: 10) | 10 |
| Two cards against one card of the same job | 1.8 to 2.2 |
| Four cards against one card of the same job (optional job) | 3.6 to 4.4 |

Where the ranges come from:

- **Part a, speed.** Two measured numbers and one guess. Measured: the one-card step, and the
  loss from small shares (0.85 at 16 sequences). Guessed: 10 to 50 ms per step for the
  exchange of gradients, more with four cards than with two. Nothing like it has been measured
  here, so the ranges are wide, and the low end of the split step is close to "no gain".
- **Part a, allocation.** The number of cards divided by the speed-up, since every card is
  charged. It cannot be under 1: **in allocation, more cards never make the same run cheaper.
  What they can buy is an earlier end.**
- **Part a, loss.** The train module's own spread between runs.
- **Part b, room.** The arithmetic above.
- **Part b, speed.** The A40 wrote at about half the H200's speed with one request and a quarter
  with 64 in the 7B runs. Two A40s working on one model will not both be busy all the time, and
  what the exchange inside every layer costs on these nodes is not known. The ranges are guesses
  around that.
- **Part b, answers.** The 32B model gave the same 450 letters on two different cards at 4 bits.
  A cut model adds up in another order, so a few letters may differ.
- **Part c.** The capacity records, and the two effects named in part c.

These are expectations, not results. Nothing here is on the site or in the README tables until it
has been measured.

## Checks that stop a run

A training job ends by itself, with exit code 3, when one of these fails:

- the checksums of the token file, the order of the text and the first weights are those of the
  train module's records;
- the gradient of the first step agrees between all cards and one card (see "the same result");
- the loss of the first step is 9.05 to 9.07;
- the held-out loss at step 1,000 is 2.10 to 2.15 (the five one-card runs: 2.121
  to 2.128). Outside it the run is not the same training, and the rest would be paid for nothing;
- the weights are the same on every card at every evaluation;
- no loss is infinite or not a number; the environment is ready within 10 minutes; no 15 minutes
  pass without a step.

And one rule that is a result and not a failure: **the main run on n cards is not started if the
split step on n cards was slower than on one card in the timed pieces.** Then the answer to "what
do n cards buy" is already there, and the run would cost n times as much to say it again.

In part b a stage ends, and the job goes on to the next, when the server has not answered after
1,800 s (the reason is taken from its log and recorded: not enough memory is a result), or
when fewer than 398 of the 450 questions are right, in which case no speed is
measured for a model that is not the same model. Nothing is tried a second time with other
settings.

In part c every copy first answers one fixed request, and the answers must be the same text. A
sweep stops after two broken rates in a row. A rate at which the load program itself sent late is
not judged.

For the module: **at 8 SU charged the work stops for a report**, and no job is
submitted a second time without asking.

## Time and allocation estimate

Charge per card hour as in the table above. Times are the sum of a job's stages; the slow case
takes the slow guess for every stage at once, and every time limit covers it.

| Part | Job | Partition | Cards | SU an hour | Expected time | If every stage is slow | Expected | Time limit | At the limit |
|---|---|---|---|---|---|---|---|---|---|
| 0 | trial | `gpuA40x4` | 2 | 1 | 12 min | 25 min | 0.20 SU | 30 min | 0.50 SU |
| a | train-a40x2 | `gpuA40x4` | 2 | 1 | 36 min | 1 h 8 min | 0.60 SU | 1 h 15 min | 1.25 SU |
| a | train-a40x4 | `gpuA40x4` | 4 | 2 | 38 min | 1 h 21 min | 1.27 SU | 1 h 30 min | 3.00 SU |
| b | split-a40x2 | `gpuA40x4` | 2 | 1 | 48 min | 2 h 15 min | 0.80 SU | 2 h 30 min | 2.50 SU |
| b | split-a40x4 | `gpuA40x4` | 4 | 2 | 39 min | 1 h 50 min | 1.30 SU | 2 h | 4.00 SU |
| c | copies-a40x2 | `gpuA40x4` | 2 | 1 | 34 min | 1 h 4 min | 0.57 SU | 1 h 15 min | 1.25 SU |
| **The recommendation** | | | | | | | **4.73 SU** | | **12.50 SU** |
| c | copies-a40x4 | `gpuA40x4` | 4 | 2 | 35 min | 1 h 4 min | 1.17 SU | 1 h 15 min | 2.50 SU |
| a | train-a100x2 | `gpuA100x4` | 2 | 2 | 27 min | 54 min | 0.91 SU | 1 h | 2.00 SU |
| b | split-a100x2 | `gpuA100x4` | 2 | 2 | 29 min | 1 h 33 min | 0.97 SU | 1 h 40 min | 3.33 SU |
| **The three optional jobs** | | | | | | | **3.05 SU** | | **7.83 SU** |

From `python -m gpubench.multigpu --show`.

- **Proposed ceiling for the module: 15 SU**, counted from the cluster's accounting as
  charged. The jobs of the recommendation at their time limits come to 12.50 SU; the rest
  is room for one 2-card job that fails and is submitted again. **At 8 SU the work
  stops for a report.** An optional job that is approved adds its charge at the limit to the
  ceiling.
- **The optional jobs, and why they are not in the recommendation.** Part c with four cards:
  the 2-card job already says whether twice the cards keep twice the load. Part a on two A100s:
  it tests the expectation that a faster card gains less from a second one, at twice the charge
  and with a longer wait. Part b on two A100s: the room is on the edge, so the likeliest result
  is a server that does not start, which the arithmetic already says.
- **Four A100s are left out.** In `gpuA100x4` they cost 4 SU an hour, more than the one
  H200 (3 SU) that holds the 32B model alone and is already measured.

### Does the H200 belong in this module

No, and the arithmetic decides it:

- A job with two H200s is charged 6 SU an hour and one with four 12 SU, and twice that in
  the partition where this project's H200 jobs have started within a day (12 and 24 SU).
  One hour of four H200s there is more than the ceiling proposed for this whole module.
- Part a: the step of this model takes 20 ms on one H200. A card that fast has the
  least to gain from a second one, by the reasoning of part a.
- Part b: the H200 holds the 32B model alone. A model that needs two H200s would be a download of
  about 145 GB that no earlier module used.
- Part c: the capacity module has no H200 sweep to multiply.

A40s answer all three questions at a sixth of the charge per card.

## The queue

What is known, read on 2027-01-01:

- **Jobs that ask for all four cards of a node do run.** In `gpuA40x4` 24 such jobs were running,
  next to 17 with two cards and 116 with one; waiting were 223, 227 and 1,286.
- **The scheduler's own estimate** for a job of one hour, asked without submitting anything
  (`sbatch --test-only`): about four days for one, two or four A40s alike (the 4-card job 11
  minutes after the others), and about nine days for two or four A100s. This project's priority
  was low that day after the training runs. The estimate is not a promise: the size module's
  H200 job waited two days without starting.
- **Priority** grows with the time a job has waited and falls with what the project has used
  lately, which is forgotten by half every day. Each job that runs pushes the others back a
  little.

How the plan copes:

- **Nothing depends on a 4-card job.** Every part has a 2-card job that answers "what does a
  second card buy" by itself, and the 4-card training job repeats the 2-card pieces, not the
  other way round.
- **All jobs are submitted together after the trial**, so that they wait at the same time and not
  one after the other.
- **Short time limits**: the longest is 2 h 30 min. A short job fits into gaps that a long one
  does not.
- **No interactive and no preemptible partition**, as in every module.
- **If a 4-card job has not started two weeks after it was submitted**, the question comes back:
  wait on, or report with two cards only.

## To check first

Before anything is submitted:

| | Read on 2027-01-01 | Still to confirm |
|---|---|---|
| The charging rule | the largest of cores, memory and cards, by the partitions' weights | the trial's charge in the accounting |
| Cards on a node, largest request | 4 (A40, A100), 8 (A100x8, H200); no lower limit per user found | |
| Cores and memory with a card | 16 cores and 62.5 GiB on the A40 and A100 nodes | |
| The 32B model, 16-bit and 4-bit, and the 7B model | in the cluster's model cache | checksums at the start of each job |
| The token file of the train module | used by every job of the train module | that it is still there; its checksum is in the records |
| The settings for several cards in the installed serving program | not read: its list of settings did not come back from the login node in time | read in the trial, before any server is started |
| Shared memory for the server's processes | 126 GB on a login node | on a compute node, in the trial |
| What the cards are connected by | not readable without a job | read in the trial |
| The queue | see above | read again on the day of submitting |

When the results arrive: the checks of "Checks that stop a run"; every card's own record of how
busy it was; the timed piece with the main run's setting against the main run's own speed; the
2-card pieces of the two training jobs against each other.

## Limits, stated beforehand

- **One node.** Up to four cards that share one board. Several nodes is a later item of the
  roadmap.
- **One run per setting.** The repeats are the 2-card pieces that both training jobs run, and the
  one-card yardsticks of parts b and c.
- **A small model in part a.** It shows what working together costs against a step of a known
  size, and whether a split run is the same training. It does not show how a model that fills its
  cards behaves. The larger model is timed for 100 steps and never trained.
- **One way of working together in each part**: gradients averaged every step; the serving
  program's own cutting of a model (and its other way in one stage); requests sent in turn.
- **What the cards are connected by is read, not varied.** Nothing here compares a fast link
  between cards with a slow one.
- **Part b is compared across jobs and days** with the H200 and with the 4-bit version, except
  for the three cells of the 4-bit version that run in the same job.
- **Part c has no balancer.** The load program shares out the requests itself. What a real
  balancer adds in delay or takes away in evenness is not measured.
- **The time a job waited in the queue is not part of any speed.**
- **No price in money.** This project has no hourly price for these cards.

## What is written and what is not

Written with this plan, and tested on a laptop: `configs/plan_multigpu.yaml`, and in
`gpubench/multigpu.py` the charging rule, the dealing of a step to the cards, the room
arithmetic, the timed pieces and the time and charge of every job. The tests also check, with a
toy-sized model on a processor, that the averaged gradients of equal shares are the gradient of
the whole step.

Not written: the training loop for several cards, the stages of parts b and c, the job scripts,
the report. They are written after the decision, for this repository, and tried at toy size
before the trial.

## Open points for the decision

1. Which parts: the trial with a, b and c on A40s as recommended, or fewer; and which of the three
   optional jobs, if any.
2. Part a: the step split over the cards for the main run, as proposed, with the larger steps as
   timed pieces only.
3. Part b: the extra stage with the other way of splitting.
4. Whether the other jobs wait for the trial, as proposed, or everything is submitted at once.
5. The ceiling of 15 SU and the report at 8 SU.
