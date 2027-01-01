# Train-from-scratch records

What `cluster/slurm/job_train.sbatch` wrote: a GPT of 29.7 million weights, written for this
repository, trained from random weights on the TinyStories text, the same pieces in the same order
on every card. The plan, and what was expected beforehand: [docs/PLAN_TRAIN.md](../../docs/PLAN_TRAIN.md).

**All four parts of the plan are measured: one run each on an A40, an A100 and an H200, a second
run on an A40, and the same run with 32-bit arithmetic on an A40 (2026-12-28 to 2027-01-01, UTC).**
Each is one run. Explained as a page, built from these records:
[Training a small model from scratch](https://ddaniel-code.github.io/Gpu-inference-bench/train.html).

| Directory | Part of the plan | What |
|---|---|---|
| `prepare/` | A | the tokenizer made from the training text (`tokenizer.json`: word pieces, no stories) and the counts and checksums of the token files (`tokens.json`) |
| `a40/`, `a100/` | A | the main run and the six timed pieces on an A40 (48 GB) and an A100 (40 GB) |
| `h200/` | B | the same on an H200 (141 GB) |
| `a40-again/` | C | the main run a second time on an A40: same seed, same text, same first weights |
| `a40-32bit/` | D | the main run on an A40 with 32-bit arithmetic in place of mixed precision, everything else the same |

In a job's directory: `main/steps.jsonl` (every step: loss, learning rate, seconds, size of the
gradient), `main/evals.jsonl` (every evaluation), `main/samples.json` (what the model wrote),
`main/summary.json`, `grid/cells.jsonl` and `grid/steps.jsonl` (the timed pieces), `env.json`,
`pip_freeze.txt` and the samples of the card's state. The weights after the last step stay on the
cluster. [report.md](report.md) and `report.json` are made from these files by
`python -m gpubench.train_report`; the numbers on this page are taken from there and from
`charges.json` (what the cluster's accounting states for each job).

## In short

- **The same run took 23.3 / 10.4 / 4.1 minutes of training on the A40 / A100 / H200**:
  12,000 steps, 393 million tokens, at 281 / 633 / 1,579 thousand tokens a second. The A100 is
  2.25 times as fast as the A40 and the H200 2.50 times as fast as the A100 (5.6 times the A40).
- **In allocation the A40 and the A100 cost about the same, and the H200 more than twice as much.** Up to
  the end of the main run, by the job's own clock: 0.21 / 0.20 / 0.50 SU. The A100 is charged twice the
  A40's rate and is a little more than twice as fast. The H200 ran in the dearer of its two partitions
  (6 SU an hour); at the 3 SU of the other one the same seconds would come to 0.25 SU.
- **The cards end at the same loss.** Held-out loss after the last step: 1.4160 / 1.4169 / 1.4152, a largest
  difference of 0.0017 nats. The second run on the A40 ends at 1.4153, 0.0006 from the first.
  So one card does not repeat itself exactly either. The A40 and the H200 runs differ by 0.0007, about as
  much as the two A40 runs; the A100 run lies 0.0010 to 0.0017 from the other three. With one repeat it cannot be
  said whether that is more than chance. All of it is far inside what the plan allowed (0.03 between
  cards, 0.02 between two runs on one card).
- **Every level of loss is reached at the same step on every card**, with one exception of one
  evaluation: the levels 3, 2.5, 2, 1.75 at steps 500, 750, 1,500, 3,250 in all five runs, and 1.5 at step
  10,000 in four runs and at the next evaluation, step 10,250, on the A100, whose loss at step 10,000 was
  1.5003. So between cards the time to a loss is the time of a step, as the plan said beforehand:
  1.5 was reached after 19.5 / 8.9 / 3.5 minutes of training.
- **What makes a step fast:** mixed precision, by far: 3.6 / 7.3 / 7.2 times as fast as plain 32-bit arithmetic.
  With 32-bit arithmetic the A100 is only 1.11 times as fast as the A40. Compiling adds a factor of
  1.30 / 1.37 / 1.53. Four times as many sequences in a step gain 8 / 7 / 8 %, a quarter as many
  lose 15 / 22 / 25 %. The large card gains no more from large steps than the small ones.
- **32-bit arithmetic ends at the same loss and takes 3.6 times as long.** On the A40 the run with 32-bit
  arithmetic ends at 1.4140; the two runs with mixed precision, evaluated with 32-bit arithmetic, at
  1.4158 and 1.4151. The differences, 0.00175 and 0.00112, are inside the 0.03 the plan allowed and about as
  large as those between cards. It took 83.8 minutes of training against 23.3, and 0.74 SU against 0.21.
- **Against the expectations:** 33 of 38 ranges written down beforehand hold. The 5 that do not are all
  speed ratios, and all are larger than expected (see below).
- **The written samples have not been read by a person yet**, so nothing is said about them here.

## Checked first

The checks the plan names ("To check first when the results arrive"):

| Check | | What the records say |
|---|---|---|
| first loss | ok | a40 9.06123, a100 9.06123, h200 9.06124, a40-again 9.06123, a40-32bit 9.06113; expected 8.9 to 9.2 |
| held-out loss at step 1,000 | ok | a40 2.12803, a100 2.12698, h200 2.12399, a40-again 2.12086, a40-32bit 2.12776; has to be under 4.0 |
| every run ended by itself | ok | a40 ok, a100 ok, h200 ok, a40-again ok, a40-32bit ok |
| the token file is long enough | ok | 458,303,660 tokens; the run reads 393,216,001 |
| the same token file in every job | ok | 1 checksum(s) in 5 jobs: c3e30cfd0f98 |
| the same first weights in every job | ok | 1 checksum(s) in 5 jobs and 18 timed pieces: d04e5ad21eee |
| the same order of the text in every job | ok | 1 checksum(s) in 5 jobs: b372567d8770 |
| number of weights | ok | 29,676,544; the plan counts 29,676,544 |
| the card was busy during the main run (90 % or more) | ok | a40 98.4 %, a100 96.6 %, h200 91.9 %, a40-again 98.4 %, a40-32bit 99.5 % |
| the timed piece with the main run's setting agrees with the main run (within 5 %) | ok | a40 1.015 times the main run's usual step, a100 1.001 times the main run's usual step, h200 1.002 times the main run's usual step |
| the samples are read by a person |  | not something a program can check |

- **Every job did all of its work and no stop rule applied.** In each of the five runs: 12,000 steps
  numbered without a gap, 48 evaluations on the same 1,048,576 held-out tokens, the evaluation of the
  whole held-out text, 8 samples of 200 tokens; in the three jobs with timed pieces, all six pieces ran.
  Each job was started once.
- **The first weights are the same on two kinds of processor.** The A40 and A100 nodes have an AMD
  processor and the H200 node an Intel one; the checksum of the first weights is the same in all five
  runs and all 18 timed pieces.
- **No step stands out.** After the first step, the slowest step of a run took 1.01 to 1.19 times the
  usual one. The token file was read in 3 to 6 s in every job.
- **Where the card was not busy all the time:** the H200, 91.9 % over the main run (evaluations
  included) and 89 % in the timed piece with 16 sequences a step. The A40 and the A100 were busy
  98.4 % and 96.6 % over the main run.

## Against the expectations

| | Expected: A40 | A100 | H200 | Measured: A40 | A100 | H200 |
|---|---|---|---|---|---|---|
| Tokens in the training file, million | 440 to 540 | 440 to 540 | 440 to 540 | 458.3 | 458.3 | 458.3 |
| Loss at the first step (ln 8192 = 9.01) | 8.9 to 9.2 | 8.9 to 9.2 | 8.9 to 9.2 | 9.06123 | 9.06123 | 9.06124 |
| Training speed in the main run, thousand tokens a second | 120 to 500 | 200 to 1000 | 250 to 2500 | 280.9 | 632.6 | 1579.4 |
| The same, against the next smaller card |  | 1.6 to 2.2 | 1.2 to 2.6 |  | **2.252** | 2.497 |
| Card busy during the main run, % of the time | 90 to 100 | 90 to 100 | 50 to 100 | 98.4 | 96.6 | 91.9 |
| Peak memory in the main run, GiB | 3 to 14 | 3 to 14 | 3 to 14 | 10.09 | 10.3 | 10.64 |
| Mixed precision against 32-bit, both compiled, times as fast | 1.5 to 3.5 | 1.5 to 3.5 | 1.3 to 3.5 | **3.593** | **7.345** | **7.237** |
| Compiled against not compiled, mixed precision, times as fast | 1 to 1.5 | 1 to 1.5 | 1 to 1.5 | 1.297 | 1.369 | **1.526** |
| 16 sequences a step against 64, times as fast | 0.4 to 0.95 | 0.4 to 0.95 | 0.4 to 0.95 | 0.85 | 0.779 | 0.746 |
| 256 sequences a step against 64, times as fast | 1 to 1.4 | 1 to 1.4 | 1.05 to 2.2 | 1.079 | 1.073 | 1.082 |
| Held-out loss after the last step, nats per token | 1.2 to 1.8 | 1.2 to 1.8 | 1.2 to 1.8 | 1.41597 | 1.41694 | 1.41525 |
| Lowest of the five loss levels that is reached | 1.5 to 2 | 1.5 to 2 | 1.5 to 2 | 1.5 | 1.5 | 1.5 |
| Largest difference in that loss between two cards | 0 to 0.03 | 0 to 0.03 | 0 to 0.03 | 0.00169 |  |  |
| Part C: difference in that loss between two runs on the A40 | 0 to 0.02 |  |  | 0.00064 |  |  |
| Part D: difference in that loss between 32-bit and mixed, A40 | 0 to 0.03 |  |  | 0.00175 |  |  |

Bold is outside its range. The difference between cards is one number for all three and stands in
the first column. Speed is all tokens over all seconds of training steps, the compiling included. The 5 outside:

| | Card | Expected | Measured | |
|---|---|---|---|---|
| The same, against the next smaller card | a100 | 1.6 to 2.2 | 2.252 | **outside** |
| Mixed precision against 32-bit, both compiled, times as fast | a40 | 1.5 to 3.5 | 3.593 | **outside** |
| Mixed precision against 32-bit, both compiled, times as fast | a100 | 1.5 to 3.5 | 7.345 | **outside** |
| Mixed precision against 32-bit, both compiled, times as fast | h200 | 1.3 to 3.5 | 7.237 | **outside** |
| Compiled against not compiled, mixed precision, times as fast | h200 | 1 to 1.5 | 1.526 | **outside** |

- **Mixed precision against 32-bit, on all three cards.** The 32-bit pieces run plain 32-bit
  arithmetic: the faster, less exact 32-bit mode of these cards (TF32) is off, as docs/PLAN_TRAIN.md
  says. The range was written with less of a gap in mind. How much of the factor TF32 would take back
  was not measured.
- **The A100 against the A40: 2.25, expected up to 2.2.** The range came from the fine-tuning module's 1.7
  to 2.1 for a 7B model.
- **Compiling on the H200: 1.53, expected up to 1.5.** Just above the range.

Every range of the plan that a run can judge is in this table.

## The runs

| | A40 | A100 | H200 | A40, second run | A40, 32-bit |
|---|---|---|---|---|---|
| Minutes of training steps | 23.3 | 10.4 | 4.1 | 23.4 | 83.8 |
| Seconds of the 48 evaluations during the run | 76 | 33 | 15 | 76 | 236 |
| Minutes from the start of the job to the end of the main run | 25.7 | 11.9 | 5.0 | 25.7 | 89.0 |
| SU up to there | 0.214 | 0.199 | 0.501 | 0.214 | 0.742 |
| Minutes the whole job ran, as charged | 29.8 | 15.2 | 6.6 | 25.9 | 89.2 |
| Tokens a second over the run | 280,879 | 632,636 | 1,579,410 | 280,347 | 78,228 |
| Tokens a second, a usual step | 283,509 | 650,288 | 1,659,139 | 282,678 | 78,138 |
| First step (with compiling), seconds | 16.1 | 16.5 | 11.6 | 16.0 | 14.1 |
| Card busy, % | 98.4 | 96.6 | 91.9 | 98.4 | 99.5 |
| Power, W | 296.4 | 391.2 | 667.7 | 296.7 | 298.1 |
| Peak memory as `nvidia-smi` shows it, GiB | 10.1 | 10.3 | 10.6 | 10.1 | 13.6 |
| Peak memory as PyTorch counts it, GiB | 7.4 | 7.4 | 7.4 | 7.4 | 12.4 |
| Loss of the first step | 9.06123 | 9.06123 | 9.06124 | 9.06123 | 9.06113 |
| Held-out loss after the last step, whole held-out text | 1.41597 | 1.41694 | 1.41525 | 1.41533 | 1.41401 |
| The same, evaluated with 32-bit arithmetic | 1.41576 | 1.41673 | 1.41503 | 1.41513 | 1.41401 |
| The same per character of text | 0.34196 | 0.34220 | 0.34179 | 0.34181 | 0.34149 |

The whole job of a card also unpacks the environment, reads the tokens, writes the samples and runs
the timed pieces; the second A40 job and the 32-bit job have no timed pieces. Memory includes the token file on the card
(0.9 GiB). A model that knows nothing has a first loss of 9.01.

### When each level of held-out loss was first reached

On the 1,048,576 held-out tokens that every evaluation reads. Step, then minutes of training, then
SU from the start of the job.

| Level | A40 | A100 | H200 | A40, second run | A40, 32-bit |
|---|---|---|---|---|---|
| 3 | 500; 1.2 min; 0.015 SU | 500; 0.7 min; 0.022 SU | 500; 0.4 min; 0.073 SU | 500; 1.2 min; 0.014 SU | 500; 3.6 min; 0.035 SU |
| 2.5 | 750; 1.7 min; 0.019 SU | 750; 0.9 min; 0.026 SU | 750; 0.4 min; 0.082 SU | 750; 1.7 min; 0.018 SU | 750; 5.3 min; 0.050 SU |
| 2 | 1,500; 3.1 min; 0.031 SU | 1,500; 1.5 min; 0.037 SU | 1,500; 0.7 min; 0.109 SU | 1,500; 3.1 min; 0.031 SU | 1,500; 10.6 min; 0.096 SU |
| 1.75 | 3,250; 6.5 min; 0.061 SU | 3,250; 3.0 min; 0.063 SU | 3,250; 1.3 min; 0.171 SU | 3,250; 6.5 min; 0.060 SU | 3,250; 22.8 min; 0.202 SU |
| 1.5 | 10,000; 19.5 min; 0.175 SU | 10,250; 8.9 min; 0.166 SU | 10,000; 3.5 min; 0.410 SU | 10,000; 19.5 min; 0.175 SU | 10,000; 69.8 min; 0.613 SU |

An evaluation comes every 250 steps, so a level is read no more finely than that. The whole held-out
text gives a lower loss (1.416) than its first 1,048,576 tokens do at the last step (1.480): they are
different stories, not a different model.

## Do the runs end at the same model?

The plan's three points ("What the same result means"):

Points 1 to 3 are about the four runs with mixed precision; the 32-bit run has its own section below.

1. **Held-out loss after the last step.** Between cards the largest difference is 0.00169 nats
   (allowed: 0.03); between the two runs on the A40 it is 0.00064 (allowed: 0.02). The A100 run is the one
   furthest from the others. During the run the four losses stay close as well: at step 1,000 they are
   2.128, 2.127, 2.124, 2.121, and at step 12,000 1.4795, 1.4803, 1.4793, 1.4788.
2. **The levels.** Each is first reached at the same evaluation in all four runs, except 1.5, which the
   A100 run reaches one evaluation later. The plan allowed the neighbouring evaluation.
3. **The samples do not match word for word**, as the plan expected, and that is so between the two
   runs on the A40 too. Tokens that agree with the first A40 run from the start of a sample, of 200:
   A100 1 to 17; H200 0 to 7; A40, second run 0 to 17.
   The table for every sample is in [report.md](report.md).

The same in every job, by checksum: the token file, the order in which the pieces of text are read,
the first weights.

## 32-bit arithmetic against mixed precision (part D)

The main run once more on an A40 with plain 32-bit arithmetic (TF32 off), compiled, and nothing
else changed: the same first weights, the same pieces of text in the same order.

| | Mixed, first run | Mixed, second run | 32-bit |
|---|---|---|---|
| Held-out loss after the last step, evaluated with 32-bit arithmetic | 1.41576 | 1.41513 | 1.41401 |
| Held-out loss at step 1,000 | 2.128 | 2.121 | 2.128 |
| Step at which the loss 1.5 was first reached | 10,000 | 10,000 | 10,000 |
| Minutes of training steps | 23.3 | 23.4 | 83.8 |
| Tokens a second over the run | 280,879 | 280,347 | 78,228 |
| Peak memory as `nvidia-smi` shows it, GiB | 10.1 | 10.1 | 13.6 |
| SU up to the end of the main run | 0.214 | 0.214 | 0.742 |

- **The loss is the same within what two runs differ by anyway.** The 32-bit run ends 0.00175 and 0.00112
  below the two mixed runs, which are 0.00063 apart; the plan allowed 0.03. It is the lowest of the three,
  but with one run of each kind it cannot be said whether 32-bit arithmetic ends lower or this run did.
  Every level of loss is first reached at the same evaluation as in the first mixed run.
- **Which arithmetic evaluates the weights matters less still:** the weights of a mixed run, evaluated
  with 32-bit arithmetic in place of mixed, give a loss 0.0002 lower, in all four mixed runs.
- **The price is time:** 3.59 times the minutes of training and 3.47 times the allocation of the mixed run for
  the same loss on this card, and 3.5 GiB more memory. Over the whole run mixed precision is 3.59 times as
  fast; the 100 timed steps had said 3.59.
- **The samples differ from the first mixed run's as much as the other runs' do:** 0 to 7 of 200 tokens
  agree from the start of a sample.
- **The timed piece said how long this would take.** 100 timed steps with this setting gave 80,079 tokens
  a second in the first A40 job; a usual step of this run gives 78,138, 2.5 % fewer.

## The timed pieces

20 untimed steps, then 100 timed ones, each piece from the same first weights and the same first
pieces of text. Tokens a second, from the median step:

| Arithmetic | Compiled | Sequences a step | A40 | A100 | H200 | Peak memory (PyTorch), GiB |
|---|---|---|---|---|---|---|
| 32-bit | no | 64 | 75,806 | 86,209 | 218,148 | 13.3 to 13.4 |
| 32-bit | yes | 64 | 80,079 | 88,658 | 229,613 | 12.4 |
| mixed | no | 64 | 221,780 | 475,657 | 1,088,638 | 9.4 |
| mixed | yes | 64 | 287,716 | 651,192 | 1,661,663 | 7.4 |
| mixed | yes | 16 | 244,610 | 507,559 | 1,239,334 | 2.8 |
| mixed | yes | 256 | 310,553 | 698,417 | 1,797,230 | 25.7 |

All 18 pieces ran; none ran out of memory, also not the one with 256 sequences on the A100's 40 GB.
The piece with the main run's setting gives 1.015 / 1.001 / 1.002 times the speed of the main run's usual step.
The first step of a compiled piece takes 6 to 12 s, the main run's 12 to 16 s; the main run's first step is
also the first use of the card in the job, and how the difference divides was not looked into. No job
takes compiled code from another job. Time per step, how busy the card was and the first step of
every piece are in [report.md](report.md).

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
| a100 | A | `gpuA100x4` | 2026-12-29 08:20 | 15 min 10 s | 1 | 0.25 SU |
| a40 | A | `gpuA40x4` | 2026-12-29 11:35 | 29 min 50 s | 0.5 | 0.25 SU |
| a40-again | C | `gpuA40x4` | 2026-12-29 16:06 | 25 min 54 s | 0.5 | 0.22 SU |
| a40-32bit | D | `gpuA40x4` | 2027-01-01 05:47 | 89 min 13 s | 0.5 | 0.74 SU |
| **In all** | | | | | | **2.18 SU** of at most 15 |

The plan expected 12 minutes for `prepare`, 43 minutes for `a40`, 26 minutes for `a100`, 18 minutes for `h200`, 35 minutes for `a40-again`, 76 minutes for `a40-32bit`:
3.59 SU with the H200 job in the partition it ran in. The tokenizer job also ran a short trial of the
training code on its A40 (40 steps of the main run and 8 steps of every timed piece); that trial is
not a measurement and its records are not here.

## Limits

- **One run per card, one seed.** The second A40 run is the only repeat, and the 32-bit run is one run. Nothing here separates a
  card from the node it sits in or from the hour of the run, and a difference of a few percent in
  speed between two cards of one kind would not be seen.
- **One model, one text, one set of settings, none of them tuned.** A better learning rate would
  reach every loss sooner on every card.
- **A small model says little about large ones.** It uses about 10 GiB on every card, 11 of the
  H200's 140. What limits its speed need not be what limits a model a thousand times its size.
- **Time to a loss between cards is step time**, as the plan said and the levels show.
- **The loss is a number about this text**, simple stories. No score is given to the samples.
- **No price in money.** These cards are not rented by the hour in this project.
