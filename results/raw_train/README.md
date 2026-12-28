# Train-from-scratch records

What `cluster/slurm/job_train.sbatch` wrote: a GPT of 29.7 million weights, written for this
repository, trained from random weights on the TinyStories text, the same pieces in the same order
on every card. The plan, and what was expected beforehand: [docs/PLAN_TRAIN.md](../../docs/PLAN_TRAIN.md).

**So far one card has run: the H200 (part B, 2026-12-28 UTC), once.** The jobs of part A (A40 and
A100) and part C (the A40 a second time) are waiting in the queue; part D (32-bit arithmetic on the
A40) is submitted when the A40 job is in. Until the A40 and the A100 are here, nothing below says
anything about one card against another.

| Directory | Part of the plan | What |
|---|---|---|
| `prepare/` | A | the tokenizer made from the training text (`tokenizer.json`: word pieces, no stories) and the counts and checksums of the token files (`tokens.json`) |
| `h200/` | B | the main run and the six timed pieces on an H200 (141 GB) |

In a card's directory: `main/steps.jsonl` (every step: loss, learning rate, seconds, size of the
gradient), `main/evals.jsonl` (every evaluation), `main/samples.json` (what the model wrote),
`main/summary.json`, `grid/cells.jsonl` and `grid/steps.jsonl` (the timed pieces), `env.json`,
`pip_freeze.txt` and the samples of the card's state. The weights after the last step stay on the
cluster. [report.md](report.md) and `report.json` are made from these files by
`python -m gpubench.train_report`; the numbers on this page are taken from there.

## In short

- **The whole run on the H200 took 4.1 minutes of training**: 12,000 steps, 393 million
  tokens, 1.58 million tokens a second over the run (1.66 million in a usual step; the first step
  took 11.6 s because the model is compiled in it). With unpacking, reading the tokens, 48 evaluations,
  the samples and the timed pieces the job ran 6.6 minutes and was charged 0.66 SU.
- **The held-out loss fell to 1.415 nats per token** on the whole held-out text
  (0.342 per character). All five levels of the plan were reached: 3 at step 500, 2.5 at step 750, 2 at step 1,500, 1.75 at step 3,250, 1.5 at step 10,000.
  The level 1.5 was reached 3.5 minutes into training; the 2,000 steps after it lowered the loss on those tokens by another 0.02.
- **What makes a step fast on this card:** mixed precision, by far. It is 7.2 times as fast as plain 32-bit
  arithmetic (1,661,663 against 229,613 tokens a second, both compiled). Compiling adds a factor of 1.53
  with mixed precision and 1.05 with 32-bit. Four times as many sequences in a step gain 8 %;
  a quarter as many lose 25 %.
- **Against the expectations:** 9 of 11 ranges that can be judged so far hold. The two that do not are both
  about speed in the timed pieces, and both are faster than expected (see below).
- **Not judged yet:** whether the cards end at the same loss, how far two runs on one card differ,
  and whether 32-bit arithmetic trains a better model. Those need parts A, C and D.

## Checked first

The checks the plan names ("To check first when the results arrive"), for the jobs that are in:

| Check | | What the records say |
|---|---|---|
| first loss | ok | h200 9.06124; expected 8.9 to 9.2 |
| held-out loss at step 1,000 | ok | h200 2.12399; has to be under 4.0 |
| every run ended by itself | ok | h200 ok |
| the token file is long enough | ok | 458,303,660 tokens; the run reads 393,216,001 |
| the same token file in every job | ok | 1 checksum(s) in 1 jobs: c3e30cfd0f98 |
| the same first weights in every job | ok | 1 checksum(s) in 1 jobs and 6 timed pieces: d04e5ad21eee |
| the same order of the text in every job | ok | 1 checksum(s) in 1 jobs: b372567d8770 |
| number of weights | ok | 29,676,544; the plan counts 29,676,544 |
| the card was busy during the main run (90 % or more) | ok | h200 91.9 % |
| the timed piece with the main run's setting agrees with the main run (within 5 %) | ok | h200 1.002 times the main run's usual step |
| the samples are read by a person |  | not something a program can check |

- **The samples have not been read by a person yet.** They are in `h200/main/samples.json`. The plan
  says that nothing is said about them before that, and nothing is said here.
- The card was busy 91.9 % of the time over the main run, evaluations included. In the timed piece
  with the same setting it was busy 97 %, and 89 % with 16 sequences a step: with small steps
  the card is not busy all the time.
- The checksums of the token file, the first weights and the order of the text can only be compared
  between jobs when a second job is in. Within this job the six timed pieces started from the same
  first weights as the main run.

## Against the expectations

| | Expected | H200 | |
|---|---|---|---|
| Tokens in the training file, million | 440 to 540 | 458.3 | inside |
| Loss at the first step (ln 8192 = 9.01) | 8.9 to 9.2 | 9.06124 | inside |
| Training speed in the main run, thousand tokens a second | 250 to 2500 | 1579.4 | inside |
| Card busy during the main run, % of the time | 50 to 100 | 91.9 | inside |
| Peak memory in the main run, GiB | 3 to 14 | 10.64 | inside |
| Mixed precision against 32-bit, both compiled, times as fast | 1.3 to 3.5 | 7.237 | **outside** |
| Compiled against not compiled, mixed precision, times as fast | 1 to 1.5 | 1.526 | **outside** |
| 16 sequences a step against 64, times as fast | 0.4 to 0.95 | 0.746 | inside |
| 256 sequences a step against 64, times as fast | 1.05 to 2.2 | 1.082 | inside |
| Held-out loss after the last step, nats per token | 1.2 to 1.8 | 1.41525 | inside |
| Lowest of the five loss levels that is reached | 1.5 to 2 | 1.5 | inside |

The two outside:

- **Mixed precision against 32-bit: 7.2 times as fast, expected 1.3 to 3.5.** The 32-bit pieces run plain
  32-bit arithmetic: the faster, less exact 32-bit mode of these cards (TF32) is off, as
  docs/PLAN_TRAIN.md says. The range was written with less of a gap in mind. How much of the factor
  TF32 would take back was not measured.
- **Compiled against not compiled: 1.53, expected 1 to 1.5.** Just above the range.

Not measured yet: against_smaller, between_cards, again, full_precision (they compare jobs that have not run).

## The run on the H200

| | |
|---|---|
| Steps, tokens | 12,000, 393,216,000 |
| Seconds of training steps | 249 |
| Seconds of the 48 evaluations during the run | 15 |
| Seconds of the stage (with the last evaluation, the samples, saving) | 281 |
| Tokens a second over the run | 1,579,410 |
| Tokens a second, a usual step | 1,659,139 |
| First step (with compiling), seconds | 11.6 |
| Card busy, power | 91.9 %, 667.7 W |
| Peak memory as `nvidia-smi` shows it, as PyTorch counts it | 10.6 GiB, 7.4 GiB (the token file on the card, 0.9 GiB, is part of both) |
| Loss of the first step | 9.061 (a model that knows nothing: 9.01) |
| Held-out loss after the last step, whole held-out text | 1.4152; with 32-bit arithmetic 1.4150 |
| The same per character of text | 0.3418 (4.14 characters a token) |

Level of held-out loss first reached, on the 1,048,576 held-out tokens that every evaluation reads:

| Level | Step | Tokens read, million | Seconds of training | Seconds into the job | SU up to there |
|---|---|---|---|---|---|
| 3 | 500 | 16.4 | 21 | 44 | 0.07 |
| 2.5 | 750 | 24.6 | 26 | 49 | 0.08 |
| 2 | 1,500 | 49.2 | 41 | 65 | 0.11 |
| 1.75 | 3,250 | 106.5 | 76 | 103 | 0.17 |
| 1.5 | 10,000 | 327.7 | 209 | 246 | 0.41 |

An evaluation comes every 250 steps, so a level is read no more finely than that. The whole
held-out text gives a lower loss (1.415) than its first 1,048,576 tokens do at the last step
(1.479): they are different stories, not a different model.

### The timed pieces

20 untimed steps, then 100 timed ones, each piece from the same first weights and the same first
pieces of text.

| Arithmetic | Compiled | Sequences a step | ms a step | Tokens a second | Peak memory (PyTorch), GiB | Card busy, % | First step, s |
|---|---|---|---|---|---|---|---|
| 32-bit | no | 64 | 150.2 | 218,148 | 13.4 | 99.6 | 0.16 |
| 32-bit | yes | 64 | 142.7 | 229,613 | 12.4 | 99.8 | 6.09 |
| mixed | no | 64 | 30.1 | 1,088,638 | 9.4 | 98.3 | 0.03 |
| mixed | yes | 64 | 19.7 | 1,661,663 | 7.4 | 97 | 6.61 |
| mixed | yes | 16 | 6.6 | 1,239,334 | 2.8 | 89 | 8.03 |
| mixed | yes | 256 | 72.9 | 1,797,230 | 25.7 | 98.7 | 7.95 |

The first step of a compiled piece takes 6 to 8 s, the main run's took 11.6 s. The main run's first
step is also the first use of the card in the job; how the difference divides was not looked into.
No job takes compiled code from another job.

## The text as tokens

| | Training file | Held-out file |
|---|---|---|
| Stories | 2,119,489 | 21,990 |
| Characters | 1,889,606,389 | 19,089,665 |
| Tokens | 458,303,660 | 4,610,236 |
| Characters a token | 4.12 | 4.14 |

The tokenizer was made in 113 s and the files were turned into tokens in 158 s, on 4 processor
cores. The run reads 393,216,000 of the 458,303,660 training tokens, 86 % of one pass.
The training file gives 2,119,489 stories here and 2,119,719 in the Hub's own count of its copy,
230 fewer. This count leaves out pieces between two end marks that hold no text; whether that is
the whole difference was not looked into. The held-out file begins in the middle of a story; that
piece is kept as it is.

## Allocation

| Job | Part | Partition | Started (UTC) | Ran | SU per GPU hour | Charged |
|---|---|---|---|---|---|---|
| prepare | A | `gpuA40x4` | 2026-12-28 10:08 | 7 min 7 s | 0.5 | 0.06 SU |
| h200 | B | `gpuH200x8-interactive` | 2026-12-28 14:51 | 6 min 35 s | 6 | 0.66 SU |
| **So far** | | | | | | **0.72 SU** of at most 15 |

The plan expected 12 minutes for the tokenizer job and 18 for the H200 job (1.79 SU in this
partition). The tokenizer job also ran a short trial of the training code on its A40 (40 steps of
the main run and 8 steps of every timed piece); that trial is not a measurement and its records
are not here.

## Limits

- **One run on one card so far.** No repeat. Nothing here separates the card from the node it sits
  in or from the hour of the run.
- **One model, one text, one set of settings, none of them tuned.** A better learning rate would
  reach every loss sooner.
- **A small model says little about large ones.** It uses 11 of this card's 140 GiB.
- **The loss is a number about this text**, simple stories. No score is given to the samples.
- **No price in money.** These cards are not rented by the hour in this project.
