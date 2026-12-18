# Compression module: plan and cost estimate (written 2026-12-17, before any job was submitted)

**Question.** The same Qwen2.5-7B-Instruct stored with 16, 8 and 4 bits per weight: how much memory
does that save, do answers come faster or slower, and how many fewer of the same 450 questions are
answered right?

Status: measured on both cards on 2026-12-18, one run each. The results, set against the
expectations below, are in [results/raw_compress/README.md](../results/raw_compress/README.md)
and [explained as a page](https://ddaniel-code.github.io/Gpu-inference-bench/compress.html).
The rest of this file is the plan as it was written before the runs; only this paragraph and the
last section were added afterwards.

## What runs

| | |
|---|---|
| GPUs | A40 48 GB and A100 40 GB: one GPU and 4 CPU cores per job on NCSA Delta |
| Model | Qwen's own published versions, pinned in `configs/models_compress.yaml`: 16 bit (the baseline of the whole benchmark), GPTQ 8 bit, GPTQ 4 bit |
| Server | vLLM 0.34.0 with identical settings for all three (`--dtype=bfloat16`, 90 % of the card's memory); it reads from the model's own files how the weights are stored |
| Speed | short prompts (about 270 tokens) with 1, 4, 16, 32 and 64 requests at once; long prompts (about 6,300 tokens) with 1 and 16; 128 output tokens, 3 timed repeats |
| Answers | the 450 questions of the benchmark, no randomness in choosing words, asked **twice** per variant |
| Memory | what the server's log states: size of the loaded weights, and room left for conversations (the key/value cache) |
| Order | 16, 8, 4 bit, one after the other in **one job on one card** |

Plan file: `configs/plan_compress.yaml`. Runner: `python -m gpubench.runner`. Comparison:
`python -m gpubench.compress`. Preparation and job: `cluster/slurm/setup_compress.sh`,
`cluster/slurm/job_compress.sbatch`.

### The models

| Bits | Repository | Revision | Weights | To download |
|---|---|---|---|---|
| 16 | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | 15.23 GB | no, already there |
| 8 | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8` | `6711f2b6fc95545efe6018c469eca6832e28cefd` | 8.86 GB | yes |
| 4 | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` | `e9c932ac1893a49ae0fc497ad6e1e86e2e39af20` | 5.58 GB | yes |

Together 14.4 GB to download. All are Apache-2.0 and need no login. 8 bits is not half of 16 and 4
bits not a quarter, because the word tables at both ends of the model stay in 16 bits.

### Why it is done this way

- **Only the bit count changes.** Both compressed versions come from the same maker and the same
  method (GPTQ, groups of 128 weights, symmetric). In all three the arithmetic itself is done in 16
  bits; only the stored weights are smaller.
- **The 16-bit model is measured again.** Comparing with the numbers of 2026-12 would mix the effect
  of compression with a different day, node and way of starting.
- **AWQ, a second 4-bit method, is left out.** It also differs in how the numbers are rounded
  (asymmetric), so it answers another question: which 4-bit method is better. It would add 5.6 GB
  and a third to every job.
- **No H200.** By vLLM's source code, the two cards here should multiply compressed weights with the
  same routine (Marlin), and the H200 with another one (Machete). That is a separate comparison, on
  the most expensive card. The report names the routine that was really used.
- **The card's total memory use is not reported as a saving.** The server fills 90 % of the card
  whatever the model's size; what compression frees becomes room for conversations.

## What 450 questions can show

The comparison is made question by question: how many were right with 16 bits and wrong now (lost),
and how many the other way round (gained). Questions with the same outcome in both say nothing about
the difference. The test is the exact sign test on lost against gained. There are two planned
comparisons (8 bit and 4 bit, each against 16), so each is judged at 0.05 / 2 = 0.025.

The smallest real loss that this finds in four runs out of five depends on how many answers flip in
the other direction:

| Questions that flip from wrong to right | Smallest net loss found in 4 of 5 runs |
|---|---|
| 0 % | 2.1 points (10 questions) |
| 1 % | 3.5 points (16 questions) |
| 2 % | 4.3 points (20 questions) |

So **a loss of one point cannot be found with these questions**. If no difference is seen, the report
says "no difference seen" together with the largest loss that is not excluded, never "no difference".

How much changes without any compression: between the six cards of the benchmark, the same 16-bit
model gave a different answer to at most 6 of the 450 letters, and at most 3 questions changed
between right and wrong. The second pass measures the same inside this job.

The A40 is the card the answers are judged on; the A100 run repeats the same questions with the same
weights, so it is a check and not a second, independent sample.

A difference in speed counts if it is larger than 5 % and the repeats do not overlap.

## What is expected, so that the result can be compared with it

| | 8 bit | 4 bit |
|---|---|---|
| Weights in memory (16 bit: 14.29 GiB) | 8.1 to 8.7 GiB | 5.0 to 5.7 GiB |
| Speed, one short request at a time | 1.2 to 1.6 times | 1.6 to 2.2 times |
| Speed, 64 short requests at once | 0.9 to 1.4 times | 0.9 to 1.6 times |
| Speed, 16 long requests at once | 0.7 to 1.2 times | 0.7 to 1.3 times |
| Net loss of right answers, of 450 | -4 to 5 | 0 to 13 |

- One request at a time is limited by how fast the card can read the weights from its memory, so
  fewer bits should help most there.
- With many at once the arithmetic takes a larger share, and the compressed weights have to be
  unpacked first. The gain should shrink and may turn into a loss. Reading long prompts is nearly all
  arithmetic, so that is where a loss is most likely.
- The freed memory should go to conversations: on the A40 from 23.9 GiB to about 30 (8 bit) and
  about 33 (4 bit). None of the loads here fills that room, so it should not change these speeds.

These are expectations, not results. They are also in the plan file, and the report prints each one
next to what was measured. Nothing here is on the site or in the README tables until it has been
measured.

## Time and allocation estimate

The measured parts are the same cells as in the serving runs, where they took 503 s on the A40 and
223 s on the A100; a server start took 238 and 288 s. Three times that, plus the second pass of
questions and about 5 minutes to unpack the environment, gives the expected times. Charge per GPU
hour: A40 0.5 SU (`gpuA40x4`), A100 1.0 SU (`gpuA100x4`).

| Job | Expected time | Expected | Time limit | At the limit |
|---|---|---|---|---|
| A40 | 45 min | 0.4 SU | 2 h | 1.0 SU |
| A100 | 35 min | 0.6 SU | 1 h 30 min | 1.5 SU |
| **Sum** | | **1.0 SU** | | **2.5 SU** |

With every job submitted twice (one complete repeat) the limit is 5.0 SU; that is the module's
budget. Downloading and packing happen on a login node and cost nothing.

The time limits leave room for slow starts, not for the worst case of three starts that each use
their full 30 minutes. A variant is not started with less than 15 minutes left; submitting again
with the same run name measures only what is missing, and the records then show that two jobs
contributed.

A job ends early, with exit code 3, when the environment cannot be unpacked or first imported in 10
minutes each, when a server is not ready after 30 minutes, or when a round of requests that should
take at most 40 s has not ended after 5 minutes.

## To check first when the results arrive

- The number of tokens of every text is the same for all three variants. Qwen's compressed versions
  come with their own copy of the tokenizer file, which is not byte-identical to the 16-bit one; the
  report compares the counts.
- The log names the same routine on both cards.
- No request failed, and all three variants come from one job.

## Not covered

- Long or free-form answers: every question is answered with one letter, so a loss that builds up
  over a long text would not be seen.
- Other compression methods, compressing a model ourselves, and compressing the key/value cache.
- Whether the freed memory lets one card serve more people: that needs loads that fill the cache.
- Smaller cards. That the 4-bit model should fit on them follows from its size and is not tested.

## What came of it (added 2026-12-18)

- Both jobs ran once and finished: 25 min 50 s on the A40 and 15 min 05 s on the A100, 0.47 SU
  together, against 1.0 SU expected and 2.5 SU as the limit. Nothing was repeated.
- The three checks of the section above passed on both cards.
- Right beforehand: the size of the weights, the speed with many requests at once, and that 8 bit
  costs no right answers that 450 questions can show.
- Wrong beforehand: one request at a time became faster than the range said (up to 3.0 times on
  the A40 at 4 bit, where 1.6 to 2.2 was expected), and the 4-bit model lost no right answers,
  where a loss of up to 13 questions was expected. It does answer 22 of 450 questions differently.
- Not foreseen: the 16-bit server found a compiled graph from an earlier run and set 0.5 GiB less
  working memory aside than the compressed models, which were started for the first time. The
  room for conversations has to be compared with the published first start of the 16-bit model.
