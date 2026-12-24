# Size module: plan and cost estimate (written 2026-12-18, before any download or job)

**Question.** One family of models, Qwen2.5 Instruct, in sizes from 0.5 to 32 billion parameters:
when the model gets larger, how much more memory does it need, how much slower does it write, and how
many more of the same 450 questions does it answer right? And which card holds which size?

Status: all three parts are measured, one run per card: A and C on an A40 and an A100
(2026-12-22 and 2026-12-23, UTC), B on an H200 (2026-12-24). The results, set against the expectations below, are in
[results/raw_size/README.md](../results/raw_size/README.md). The rest of this file is the plan as it
was written before the runs, when no part was approved; only this paragraph and the last section
were added afterwards.

## Three parts, to be decided one by one

| Part | What | Cards | To download | Expected | At the time limits |
|---|---|---|---|---|---|
| **A** | Four sizes at 16 bits: 0.5B, 1.5B, 7B, 14B | A40 and A100, one job each | 33.6 GB | 0.9 SU | 2.25 SU |
| **B** | The 32B model at 16 bits, with 7B and 14B beside it | one H200 job | 65.5 GB | 1.75 SU | 3.75 SU |
| **C** (optional) | Qwen's 4-bit versions of 7B, 14B and 32B | A40 and A100, one job each | 29.3 GB | 1.0 SU | 2.25 SU |

- **A is what an A40 and an A100 can do.** The 14B model is the largest that fits on them at 16 bits.
- **B needs an H200**, because 65.5 GB of weights fit on no other card here. That card costs six
  times an A40 per hour and has not been used for this module so far. B uses the 14B download of A.
- **C makes the 32B model fit on an A40 and an A100 by storing it in 4 bits.** That is no longer a
  comparison of size alone: see "Why it is done this way".

No part is approved. The prices are worked out under "Time and allocation estimate".

## What runs

| | |
|---|---|
| GPUs | A40 48 GB and A100 40 GB (parts A, C), H200 141 GB (part B): one GPU and 4 CPU cores per job on NCSA Delta |
| Models | Qwen's own published models, pinned in `configs/models_size.yaml` |
| Server | vLLM 0.34.0 with identical settings for every size (`--dtype=bfloat16`, 90 % of the card's memory, conversations of up to 10,240 tokens) |
| Speed | short prompts (about 270 tokens) with 1, 4, 16, 32 and 64 requests at once; long prompts (about 6,300 tokens) with 1 and 16; 128 output tokens, 3 timed repeats |
| Answers | the 450 questions of the benchmark, no randomness in choosing words, asked **twice** per size |
| Memory | what the server's log states: size of the loaded weights, and room left for conversations (the key/value cache) |
| Order | the 7B model first, then the other sizes, one after the other in **one job on one card** |

Plan files: `configs/plan_size.yaml` (A), `configs/plan_size_h200.yaml` (B),
`configs/plan_size_4bit.yaml` (C). Runner: `python -m gpubench.runner`. Comparison:
`python -m gpubench.size`. Preparation and job: `cluster/slurm/setup_size.sh`,
`cluster/slurm/job_size.sbatch`.

### The models

Checked through the Hub's API on 2026-12-18. None needs a login. Sizes are the weight files in GB of
10^9 bytes.

| Part | Size | Bits | Repository | Revision | Licence | Weights | To download |
|---|---|---|---|---|---|---|---|
| A | 0.5B | 16 | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 | 0.99 GB | yes |
| A | 1.5B | 16 | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | Apache-2.0 | 3.09 GB | yes |
| A, B | 7B | 16 | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Apache-2.0 | 15.23 GB | no, already there |
| A, B | 14B | 16 | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | Apache-2.0 | 29.54 GB | yes |
| B | 32B | 16 | `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | Apache-2.0 | 65.53 GB | yes |
| C | 7B | 4 | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` | `e9c932ac1893a49ae0fc497ad6e1e86e2e39af20` | Apache-2.0 | 5.58 GB | no, already there |
| C | 14B | 4 | `Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4` | `08fdbde5eea15cd2aae884125fbfd604dec19818` | Apache-2.0 | 9.99 GB | yes |
| C | 32B | 4 | `Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4` | `c83e67dfb2664f5039fd4cd99e206799e27dd800` | Apache-2.0 | 19.34 GB | yes |

Two sizes of the family are left out:

- **3B** (`Qwen/Qwen2.5-3B-Instruct`, 6.17 GB). Its licence on the Hub is "qwen-research", not
  Apache-2.0. Without it the step from 1.5B to 7B is a factor of five in size. Adding it later would
  take 6.2 GB and about five minutes of each job in part A.
- **72B** (`Qwen/Qwen2.5-72B-Instruct`, 145.41 GB). Its licence is "qwen", not Apache-2.0, and its
  weights are larger than the 125.8 GiB that the server may use on one H200. It would need two
  cards at once, which this project has not done.

### Downloads

| Part | Models to download | Size |
|---|---|---|
| A | 0.5B, 1.5B, 14B | 33.62 GB |
| B | 32B | 65.53 GB (and the 14B model of part A: 29.54 GB if A is not done) |
| C | 14B and 32B in 4 bits | 29.33 GB |
| **All** | | **128.48 GB** |

They go next to the models that are already there, in the project's model cache on the cluster's
shared work storage. That cache holds 58 GB today and the storage's quota is 1,000 GB, of which 116
GB are used. Downloading happens on a login node and costs no allocation. `setup_size.sh` is given
the parts by name, prints how much it is about to download and how much room is left, and stops if
less than 50 GB would remain.

### Which card holds which size: the arithmetic

This can be worked out before anything runs. When the 7B model was started on each card for the
published serving runs, the server's log stated how much memory it may use and how much of it
became room for conversations. What is left after the weights and the room is what the server kept
for itself. Take that as the same for every size, put another size's weights in, and the rest is
that size's room. A token of a conversation takes more memory in a larger model (12 kB in 0.5B, 57
kB in 7B, 197 kB in 14B, 262 kB in 32B), so the room is counted in long conversations of 6,400
tokens that fit at once. "no" means not even one conversation of the plan's longest length fits.

| Model | Bits | Weights, GB | a10g | l4 | a100 | a40 | l40s | h200 |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 16 | 0.99 | 233 | 233 | 446 | 507 | 507 | 1655 |
| qwen2.5-1.5b | 16 | 3.09 | 88 | 88 | 180 | 205 | 205 | 698 |
| qwen2.5-3b | 16 | 6.17 | 55 | 55 | 127 | 147 | 147 | 529 |
| qwen2.5-7b | 16 | 15.23 | 11 | 11 | 56 | 69 | 69 | 316 |
| qwen2.5-7b-gptq-int4 | 4 | 5.58 | 37 | 37 | 83 | 96 | 96 | 342 |
| qwen2.5-14b | 16 | 29.54 | no | no | 5 | 9 | 9 | 80 |
| qwen2.5-14b-gptq-int4 | 4 | 9.99 | 7 | 7 | 20 | 24 | 24 | 96 |
| qwen2.5-32b | 16 | 65.53 | no | no | no | no | no | 39 |
| qwen2.5-32b-gptq-int4 | 4 | 19.34 | no | no | 10 | 12 | 12 | 66 |
| qwen2.5-72b | 16 | 145.41 | no | no | no | no | no | no |
From `python -m gpubench.size --fit`. Only the 7B rows are measured; the others are arithmetic. The
same arithmetic gives 615,770 tokens of room for the 4-bit 7B model on the A40 and 532,826 on the
A100, and the compression runs measured 615,424 and 531,456.

What it says:

- At 16 bits the **14B model fits on the A40 and the A100, but only just**: room for about 9 long
  conversations at once on the A40 and 5 on the A100, where the 7B model had 69 and 56. The cell
  with 16 long requests at once will therefore not run 16 at once on these cards. The server lets
  the others wait. That cell then measures "a full card", and the report says so.
- The **32B model fits only on the H200** at 16 bits, and in 4 bits on the A40 and the A100, with
  room for about 12 and 10 long conversations.
- The two 24 GB cards (L4, A10G) hold nothing above 7B at 16 bits. They are not part of this plan.

## Why it is done this way

- **Within a part only the size changes.** Same maker, same family, same way of storing the weights,
  same server settings, same texts. The tokenizer files of the five 16-bit sizes are byte for byte
  the same (compared by checksum through the Hub's API), so every text is cut into the same tokens.
- **The 7B model is measured again in every job**, as in the compression runs. It is the baseline of
  that job: same node, same day, same driver. Its numbers should repeat the published ones, which is
  the first thing to check.
- **Loads, questions and repeats are those of the compression module**, so that the cells line up
  with the published data. Three things differ, each for a reason:
  1. A round of requests may take 600 s before the job gives up, not 300 s. The largest model here
     should need up to 240 s for a round that took the 7B model 40 s.
  2. Every server compiles its graph in the job (`VLLM_DISABLE_COMPILE_CACHE=1`). In the compression
     runs the 7B server found a graph from an earlier start and kept half a GiB less for itself than
     the others, so the room for conversations could not be compared like for like.
  3. Right answers are compared from each size to the next larger one, not all against one
     baseline: that is the question here. Speeds stay ratios to the 7B model.
- **The H200 part is separate**, because it is the expensive card and has not been approved. Its job
  measures 7B and 14B again next to 32B: a 32B number from an H200 cannot be set against 7B and 14B
  numbers from an A40. The two small sizes are left out there. Nobody rents an H200 for them, and
  each would add about four minutes at the highest price.
- **The 4-bit part is optional and answers a different question.** A 32B model in 4 bits against a
  7B model in 16 bits differs in size *and* in how the weights are stored. So part C compares 4-bit
  models with each other: 7B, 14B and 32B, all made by Qwen with the same method (GPTQ). Read
  together with part A it also answers a practical question: on a 48 GB card, is the 14B model in
  16 bits or the 32B model in 4 bits the better use of the memory? That last comparison is between
  two things that differ in two ways, and the report will say so.
- **The order** is 7B first, then the largest model of the part (the slowest to load), then the
  rest, so that a job that runs out of time has the comparison that matters most.

## What 450 questions can show

The comparison is made question by question, as in the compression module: how many questions only
the larger model has right (gained) and how many only the smaller one (lost). The test is the exact
sign test. In part A there are three planned comparisons (0.5B with 1.5B, 1.5B with 7B, 7B with
14B), so each is judged at 0.05 / 3 = 0.0167; in parts B and C there are two, at 0.025.

Two different models disagree far more often than one model in two ways of storing it. Between the
7B model and the two other 8B models of the benchmark, 12 and 17 of the 450 questions (3 to 4 %)
went the other way. With that much disagreement:

| Questions that flip the other way | Smallest net gain found in 4 of 5 runs (part A) | (parts B, C) |
|---|---|---|
| 2 % | 4.5 points (21 questions) | 4.3 points (20 questions) |
| 4 % | 5.8 points (27 questions) | 5.5 points (25 questions) |
| 6 % | 6.8 points (31 questions) | 6.4 points (29 questions) |

The 7B model already answers 387 of the 450 right: 143 of the 150 easy ones, 132 of the 150 of
medium difficulty and 112 of the 150 hard ones. That leaves little to gain. So:

- **The steps among the small sizes will show clearly.** Tens of questions are expected.
- **The steps from 7B to 14B and from 14B to 32B may well not show.** The expected gain (see below)
  is at or under what these questions find. If nothing is seen, the report says "no difference
  seen" with the largest gain that is not excluded, never "no difference".

A larger set of harder questions would settle that; it is listed under "Not covered".

A difference in speed counts if it is larger than 5 % and the repeats do not overlap.

## What is expected, so that the result can be compared with it

Speeds are ratios to the 7B model of the same job. All of this is also in the plan files, and the
report prints each range next to what was measured.

**Part A (16 bits, A40 and A100)**

| | 0.5B | 1.5B | 14B |
|---|---|---|---|
| Weights in memory (7B: 14.29 GiB) | 0.9 to 1.1 GiB | 2.85 to 3.1 GiB | 27.4 to 27.9 GiB |
| Room for conversations, A40 (7B: 447,488 tokens) | 3.15 to 3.40 million | 1.28 to 1.37 million | 51,000 to 61,000 |
| Room for conversations, A100 (7B: 364,544 tokens) | 2.78 to 3.00 million | 1.12 to 1.20 million | 27,000 to 36,000 |
| Speed, one short request at a time, A40 | 5.0 to 9.5 times | 3.0 to 4.6 times | 0.45 to 0.60 times |
| Same, A100 | 2.5 to 5.5 times | 2.0 to 3.4 times | 0.45 to 0.60 times |
| Speed, 64 short requests at once, A40 | 4.0 to 11.0 times | 2.8 to 4.9 times | 0.42 to 0.60 times |
| Same, A100 | 2.5 to 6.0 times | 2.2 to 4.6 times | 0.42 to 0.60 times |
| Speed, 16 long requests at once, A40 | 5.0 to 14.0 times | 3.0 to 5.2 times | 0.30 to 0.55 times |
| Same, A100 | 4.0 to 13.0 times | 2.8 to 5.2 times | 0.25 to 0.55 times |
| Right answers of 450 (7B: 384 to 390) | 170 to 260 | 275 to 335 | 390 to 415 |

**Part B (16 bits, H200)**

| | 14B | 32B |
|---|---|---|
| Weights in memory | 27.4 to 27.9 GiB | 60.9 to 61.5 GiB |
| Room for conversations (7B: 2,022,400 tokens) | 500,000 to 530,000 | 238,000 to 258,000 |
| Speed, one short request at a time | 0.45 to 0.62 times | 0.20 to 0.32 times |
| Speed, 64 short requests at once | 0.42 to 0.62 times | 0.18 to 0.30 times |
| Speed, 16 long requests at once | 0.42 to 0.62 times | 0.18 to 0.30 times |
| Right answers of 450 | 390 to 415 | 398 to 425 |

**Part C (4 bits, A40 and A100; ratios to the 4-bit 7B model)**

| | 14B, 4 bit | 32B, 4 bit |
|---|---|---|
| Weights in memory (7B, 4 bit: 5.29 GiB) | 9.2 to 9.6 GiB | 17.9 to 18.4 GiB |
| Room for conversations, A40 (7B, 4 bit: 615,424 tokens) | 149,000 to 161,000 | 76,000 to 85,000 |
| Room for conversations, A100 (7B, 4 bit: 531,456 tokens) | 125,000 to 137,000 | 58,000 to 67,000 |
| Speed, one short request at a time | 0.45 to 0.65 times | 0.22 to 0.36 times |
| Speed, 64 short requests at once | 0.40 to 0.62 times | 0.17 to 0.30 times |
| Speed, 16 long requests at once | 0.40 to 0.62 times | 0.12 to 0.30 times |
| Right answers of 450 (7B, 4 bit: 385 to 392) | 388 to 415 | 396 to 425 |

Where the ranges come from:

- **Weights:** the size of the files, plus the 0.1 GiB that the 7B model took beyond its files.
- **Room:** the arithmetic of the table above, with a margin, because a larger model may keep more
  working memory for itself than the 7B model did.
- **Speed of larger models:** one request at a time is limited by how fast the card reads the
  weights, and many at once by the arithmetic. Both grow with the size of the model: 14B is 1.9
  times 7B and 32B is 4.3 times. On the A40 and the A100 the 14B model cannot hold 16 long
  conversations, so that cell should fall further.
- **Speed of smaller models:** this is where the ranges are widest, because the least is known beforehand. A model
  15 times smaller will not write 15 times faster: every token also costs a fixed amount of work in
  the server and on the processor cores, and that share grows as the model shrinks. The faster the
  card, the sooner that limit is reached, so the gain should be smaller on the A100 than on the A40.
  The report shows for every cell how busy the card was; under 90 % the card was not the limit.
- **Right answers:** Qwen publishes scores on a similar set of questions (MMLU-redux: 24.1, 50.7,
  75.4, 80.0 and 83.9 % for 0.5B, 1.5B, 7B, 14B and 32B, from
  [their release post](https://qwenlm.github.io/blog/qwen2.5-llm/)). The 7B model answers 112 of
  this benchmark's 150 hard questions, which is 74.7 %, so the hard third should follow those
  scores. The easier two thirds are guessed from there. The 0.5B score is near what picking at
  random gives; its range is the widest.

These are expectations, not results. Nothing here is on the site or in the README tables until it has
been measured.

## Time and allocation estimate

Times are scaled from the compression runs (a 7B stage took 583 s on the A40 and 285 s on the A100)
and the published H200 run (428 s), by the speed ratios above, plus the time to read larger weight
files from shared storage. Charge per GPU hour, read from the partitions' settings on 2026-12-18:
A40 0.5 SU (`gpuA40x4`), A100 1.0 SU (`gpuA100x4`), H200 3.0 SU (`gpuH200x8`) or 6.0 SU
(`gpuH200x8-interactive`, at most one hour per job). The compression jobs were charged for the GPU
only: 4 cores and 32 GB of memory added nothing, and 64 GB on the H200 would add nothing either.

| Part | Job | Expected time | Expected | Time limit | At the limit |
|---|---|---|---|---|---|
| A | A40 | 50 min | 0.4 SU | 2 h | 1.0 SU |
| A | A100 | 30 min | 0.5 SU | 1 h 15 min | 1.25 SU |
| **A** | | | **0.9 SU** | | **2.25 SU** |
| B | H200, `gpuH200x8` | 35 min | 1.75 SU | 1 h 15 min | 3.75 SU |
| **B** | | | **1.75 SU** | | **3.75 SU** |
| C | A40 | 55 min | 0.5 SU | 2 h | 1.0 SU |
| C | A100 | 30 min | 0.5 SU | 1 h 15 min | 1.25 SU |
| **C** | | | **1.0 SU** | | **2.25 SU** |
| **All three** | | | **3.65 SU** | | **8.25 SU** |

About the H200: on 2026-12-18 about 720 jobs were listed as waiting in `gpuH200x8`, about 225 of
them simply for their turn (the others were held or depended on other jobs), and 13 in
`gpuH200x8-interactive`, 8 of them for their turn. The published H200 serving run used the
interactive partition. There part B would cost twice as much, 3.5 SU expected and 6.0 SU at most,
and a job that is not done after its one hour would have to be submitted again for the rest. Which
of the two partitions to use is part of the decision on B.

One complete repeat of a part doubles its numbers. Nothing is submitted a second time without asking.

A size is not started with less than 15 minutes left; submitting again with the same run name
measures only what is missing, and the records then show that two jobs contributed. A job ends
early, with exit code 3, when the environment cannot be unpacked or first imported in 10 minutes
each, when a server is not ready after 30 minutes, or when a round of requests has not ended after
10 minutes.

## To check first when the results arrive

- The 7B model repeats what is published: speeds within a few per cent of the compression runs
  (same driver), the same room for conversations as its published first start (447,488 tokens on
  the A40, 364,544 on the A100), and 386 to 389 right answers.
- Every server's graph was compiled in the job, none loaded from an earlier run.
- The number of tokens of every text is the same for all sizes. For the 16-bit models the tokenizer
  files are identical; Qwen's 4-bit versions come with their own copy, as in the compression runs.
- No request failed, and all sizes of a card come from one job.
- How many long conversations really fit for 14B (A, B) and 32B (B, C), against the arithmetic.
- For the small sizes: in which cells the card was busy less than 90 % of the time.
- Part C: the log names the same routine for the 4-bit weights on both cards and for all three sizes.

## Not covered

- **More or harder questions.** 450 questions, most of them easy for a 7B model, are unlikely to
  separate 7B, 14B and 32B. A second, larger set (for example 1,500 hard questions) would cost
  about a minute of GPU time per size, because answers are one letter long. It would need a new
  question file, built and checked before the run, and it is not prepared.
- Long or free-form answers, where larger models are usually said to differ most.
- The 3B and 72B sizes, and other families.
- A model spread over more than one card.
- Whether a larger model with little room serves fewer people: the loads here are fixed. The
  [capacity page](https://ddaniel-code.github.io/Gpu-inference-bench/capacity.html) shows how that is
  measured for the 7B model.
- Smaller cards. What the fit table says about the L4 and the A10G is arithmetic and is not tested.

## What came of it (added 2026-12-23, part B on 2026-12-24)

- All three parts were approved, with a limit of 50 SU for the module. The six models
  (128.48 GB) were downloaded at the pinned commits; every file has the size and the checksum
  that the Hub states.
- Parts A and C ran once per card and finished: four jobs, 1.38 SU together, against 1.9 SU
  expected and 4.5 SU at the time limits. Nothing was repeated. The jobs waited between 21 and
  51 hours in the queue.
- The checks of "To check first" passed on both cards. One thing they did not ask for turned up:
  the 0.5B model gave no letter in about 115 of its 450 replies, and those count as wrong.
- Right beforehand: 60 of the 64 ranges, among them the weights, the room for conversations of
  every size, the speed of 14B and 32B against 7B, and that 450 questions do not separate 7B from
  14B.
- Wrong beforehand, the same on both cards: 0.5B with one request at a time is a little faster
  than the range (9.80 on the A40 where 9.5 was the upper end, 5.54 on the A100 where 5.5 was),
  and 1.5B answers 340 and 341 questions right where at most 335 were expected.
- The arithmetic of what fits was right about which size fits where. For 14B at 16 bits it
  promised one long conversation more than the server gave, on each card (9 and 5 worked out,
  8 and 4 measured): the larger model's server sets more working memory aside than the 7B server
  the arithmetic copies.
- Not foreseen: on the same card the 32B model in 4 bits answered more questions right than the
  14B model in 16 bits (418 against 400), with more room for conversations. That sets two
  separate jobs side by side and was not a comparison of the plan.
- Part B is one job on an H200. It waited two days in `gpuH200x8` without starting and was moved
  on 2026-12-23 to `gpuH200x8-interactive`, where an hour costs twice as much and a job may run
  for one hour at most. There it started after eight and a half hours and ran 13 min 46 s, 1.38 SU, where
  35 minutes and 3.5 SU were expected: the servers started in 44 to 82 s, and the allowance for
  reading large weight files from shared storage was not needed. Nothing was left out. With it
  the module has cost 2.75 SU in five jobs.
- Part B, right beforehand: all 13 ranges, among them 61.04 GiB of weights for 32B, room for
  248,832 tokens, and 32B writing at about a quarter of the 7B speed (0.23 to 0.26). The
  arithmetic promised 39 long conversations for 32B and the server gave 38.
- Part B, the answers: 387 / 399 / 414 of 450 right for 7B / 14B / 32B. The step from 14B to 32B is
  seen at 16 bits as at 4 bits (25 gained, 10 lost, p = 0.017 where 0.025 was the level); the step
  from 7B to 14B is not, as on the other two cards.
- Part B, not as hoped: the 7B model's speeds on the H200 are 1.1 to 6.1 % below the published
  H200 run of 2026-12-04, though the room for conversations and the answers repeat it. A new
  driver and a new kernel lie between the two runs; the same driver change moved the A40 and
  A100 speeds by at most 2.9 %. The records do not say which is the cause. The ratios between the
  sizes are within one job and do not depend on it.
- Not a comparison of the plan, and across cards: 32B at 16 bits on the H200 answered 414
  questions right, 32B at 4 bits on the A40 and the A100 418 (6 right only at 4 bits, 2 only at
  16 bits, p = 0.289). No difference that 450 questions show.
