# Train-from-scratch module: plan and cost estimate (written 2026-12-26, before any download or job)

**Question.** A small GPT is trained from random weights on the same text, in the same order, once
on each card: how long does the whole training take and what does it cost in allocation, how fast
does the loss fall, and do the cards end at the same model?

Status: all four parts were approved on 2026-12-27, with the proposed ceiling of 15 SU, the H200
job in the dearer of its two partitions and TinyStories as the text. The code is written and tested
on a laptop with a toy-sized model (see "What was written after the approval"). **All four parts are
measured, each in one run: one run per card, a second run on the A40, and the run with 32-bit
arithmetic on the A40 (2026-12-28 to 2027-01-01, UTC).** The records, set against the expectations
below, are in [results/raw_train/README.md](../results/raw_train/README.md). Part D was submitted
after the A40 job's timed piece put it at about an hour and a half; it ran 89 minutes. The rest of this
file is the plan as it was written before the approval, when nothing was downloaded and no part
was approved; only this paragraph and the section named in it were changed afterwards.

## How this differs from the fine-tuning module

The [fine-tuning module](PLAN_FINETUNE.md) timed 20 training steps of a finished 7B model. It says
what a step costs, and its own records say that they do not show whether the steps train. Here a
model is trained to the end of a fixed budget of text, so there is a loss curve, a held-out loss,
text that the model writes, and the cost of a whole job with everything in it: starting,
compiling, evaluating, saving.

One thing should be said before the runs. Every card reads the same text in the same order, so the
loss should fall at the same step on every card. **Between cards, the time to reach a loss is then
mostly the time of a step again.** What this module adds to that:

- whether the cards really do end at the same loss, and how far two runs on one card differ;
- the cost of a complete training run and not of its middle;
- which settings make a step fast for a model of this size (precision, compiling, sequences per
  step), and whether the cheaper precision reaches the same loss (part D);
- whether a card far larger than the model needs is of any use for it.

**No single target loss is set.** No run of this model exists, so one target chosen today could be
missed, or passed in the first minutes. The run has a fixed budget of text, and the time is
reported at which the held-out loss first reaches each of five levels
(3, 2.5, 2, 1.75, 1.5 nats per token). Which of them are reached is
one of the expectations below.

## Four parts, to be decided one by one

| Part | What | Cards | Expected | At the time limits |
|---|---|---|---|---|
| **A** | The tokenizer, then the main run and the short timed pieces | A40 and A100, one job each, and one short job before them | 0.88 SU | 2.62 SU |
| **B** | The same main run and timed pieces on the largest card | one H200 job | 0.89 SU (1.79) | 3.00 SU (6.00) |
| **C** (optional) | The main run a second time, same seed, same card | one A40 job | 0.29 SU | 0.75 SU |
| **D** (optional) | The main run with 32-bit arithmetic throughout | one A40 job | 0.63 SU | 1.50 SU |

- **A is the module.** Two cards, the same run on each.
- **B is the expensive card**, six times an A40 per hour. A model of 30 million weights does not
  need it. It is proposed because "is the big card of any use for a small model" is a fair
  question and the expected answer (not much) is worth a measurement. The figures in brackets are
  for the dearer of its two partitions; see the estimate.
- **C is what makes the comparison between cards readable.** Two runs with the same seed on the
  same card will not be identical (see "What the same result means"). Without C nobody can say
  whether a difference between two cards is more than that. It is the one repeat this plan
  proposes, on the cheapest card.
- **D asks whether mixed precision costs anything in loss.** The timed pieces of A already say how
  much faster it is; D says whether the model it trains is as good. It is the slowest job here.

## What runs

| | |
|---|---|
| GPUs | A40 48 GB and A100 40 GB (parts A, C, D), H200 141 GB (part B): one GPU and 4 CPU cores per job on NCSA Delta. No AWS cards, so no cost in money |
| Text | TinyStories: short stories in simple English, 1.92 GB to train on and 0.02 GB held out |
| Tokenizer | made for this plan from the training text: byte-level BPE with 8,192 tokens |
| Model | a decoder-only transformer written for this project, 29.7 million weights |
| Main run | 12,000 steps of 32,768 tokens: 393 million tokens, under one pass over the text; mixed precision, compiled; identical on every card |
| Timed pieces | six settings, 100 timed steps each, after the main run in the same job |
| Environment | the fine-tuning module's environment as it is (PyTorch 2.14.0, `tokenizers` 0.23.3): nothing new to install |
| Order in a job | the main run first, then the timed pieces, so that a job that runs out of time has the result that matters |

### The text

| | |
|---|---|
| Dataset | [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) on the Hugging Face Hub, no login needed |
| Revision | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (last changed 2024-08-12) |
| Licence | CDLA-Sharing-1.0, as stated on the dataset's card |
| Files | `TinyStories-train.txt` (1,924,281,556 bytes) and `TinyStories-valid.txt` (19,447,282 bytes): 1.94 GB to download |
| Stories | 2,119,719 to train on and 21,990 held out, as the Hub counts them in its own copy of the same data |
| Paper | Eldan and Li, "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?", [arXiv:2305.07759](https://arxiv.org/abs/2305.07759) |

Read from the Hub's API on 2026-12-26. The other files of the dataset (a second version of the
stories, an archive, a file of numbers) are not downloaded.

- **Why this text.** It was made so that a model of a few million weights can learn to write it.
  A model that fits an A40 job with room to spare then writes stories that a reader can judge,
  where the same model trained on an encyclopedia writes word salad. The paper reports a held-out
  loss of 1.20 for a model of the same width and depth as this plan's, with another tokenizer and
  far more training.
- **What the licence allows.** It lets anyone use the data and share it under the same terms. Its
  section 3.5 puts no obligations on results of computing with the data, and trained weights,
  losses, timings and text written by the model are such results. The stories themselves are not
  copied into this repository.
- **Where the text comes from.** The card says the stories were written by GPT-3.5 and GPT-4. The
  authors publish them under the licence above, and this plan relies on that. If text written by
  another company's model is not wanted here, the alternative is WikiText-103 (Wikipedia
  articles, over 100 million tokens; its card names CC BY-SA and the GFDL): the measurements would
  work the same way, and the written samples would be poor at this model size. That choice is part
  of the decision.
- **Where it is stored.** In the project's directory on the cluster's shared work storage, next to
  the model cache: the two text files, the token file made from them (about 1 GB), and the last
  weights of each run (about 0.12 GB each). About 3.6 GB in all. The storage's quota is 1,000 GB,
  of which about 245 GB were used after the size module's downloads; the number is read again
  before downloading. The download happens on a login node and costs no allocation. Nothing is
  downloaded to a laptop.

### The tokenizer

The training file is turned into tokens once, in a short job of its own, and every card reads that
one token file. The tokenizer is trained on the training file only: byte-level BPE with
8,192 tokens, one of which ends a story. Its file (a list of word pieces, no stories)
is published with the records, with the checksum of the token file.

Why not a ready-made tokenizer: the usual ones have 32,000 to 50,000 tokens, most of which never
occur in this text. With 50,000 tokens the token table alone would hold 26 million weights, about
as many as all the layers of this model.

### The model and the budget

| | |
|---|---|
| Layers, width, heads | 8, 512, 8 |
| Context | 512 tokens |
| Vocabulary | 8,192 tokens |
| Weights in the layers | 25,219,072 |
| Weights of the token table (also the output layer) | 4,194,304 |
| Weights of the positions and the last normalisation | 263,168 |
| **All weights** | **29,676,544** |
| One step | 64 sequences of 512 tokens: 32,768 tokens |
| Steps | 12,000 |
| **Tokens read in the run** | **393,216,000** |
| Evaluations during the run | 48, one every 8,192,000 tokens, each on the same 1,048,576 held-out tokens |

From `python -m gpubench.train --show`. The model is a plain GPT: learned positions, normalisation
before each sub-layer, GELU, and an output layer that shares its weights with the token table. It
is written for this repository (`build_model` in `gpubench/train.py`), not taken from a library or
from other code.

**One size.** A second size would double the cost, and what a larger model gains is the subject of
the [size module](PLAN_SIZE.md). Here the model is held fixed and the card changes.

The optimizer is AdamW (learning rate up to 0.0006 over the first 300 steps, then down along a cosine to a
tenth of that; weight decay 0.1; gradients clipped at 1). These are common settings for a
model of this size and are **not tuned**: one setting, chosen beforehand. The run stops early if
they do not train (see "To check first").

### What is varied and what is held fixed

Held fixed on every card: the text, its order, the tokenizer, the first weights, the model, the
optimizer, the number of steps, the software.

Varied in the main run: only the card.

Varied in the short timed pieces, on every card, each starting from the same first weights and
reading the same first pieces of text (20 untimed steps, then 100 timed ones):

| Precision | Compiled | Sequences per step | |
|---|---|---|---|
| 32-bit | no | 64 | |
| 32-bit | yes | 64 | |
| mixed | no | 64 | |
| mixed | yes | 64 | the setting of the main run |
| mixed | yes | 16 | |
| mixed | yes | 256 | |

"Mixed" means 16-bit numbers (bf16) inside the model and 32-bit weights and optimizer, which is
how such models are usually trained. "Compiled" means `torch.compile` with its default settings.

Left out, and why:

- **The full grid** (precision x compiled x three sizes of step would be 12 cells): the six cells
  answer the three questions one at a time, around the main setting.
- **A full run for every cell.** Only part D trains a second setting to the end.
- **Weights stored in 16 bits, 8-bit optimizers, other optimizers, other learning rates, gradient
  accumulation, more data-loading workers.** Each is a measurement of its own.
- **More than one GPU.** That is module B7.

## What is recorded

- **Every step:** loss, learning rate, seconds. Training time is counted without evaluations and
  saving; the job's whole time is recorded next to it.
- **Speed:** tokens per second over the run and for every stretch between two evaluations.
- **Memory:** peak as PyTorch counts it and as `nvidia-smi` shows it.
- **The card:** how busy it was, its power and temperature, sampled as in the other modules.
- **Held-out loss:** every 250 steps on the same 1,048,576 held-out tokens (48 points), and
  on the whole held-out file after the last step.
- **Loss at fixed amounts of text:** the points above are at the same token counts on every card.
- **Time to a loss:** for each of the five levels, the step, the training time and the allocation
  used when the held-out loss first reached it. An evaluation comes every 8.2 million
  tokens, and the time cannot be read more finely than that.
- **Samples:** 4 fixed openings, written for this plan, each continued for 200 tokens in two
  ways: always the most likely token, and drawn at random with a fixed seed.
- **For checking:** checksums of the token file, of the first weights and of the order of the
  text; the package list; driver and node type; the last weights (they stay on the cluster).
- **A timed piece:** seconds per step, tokens per second, peak memory, how busy the card was, the
  seconds spent compiling. A cell that runs out of memory is recorded as such.

## What "the same result" means

The same on every card, bit for bit, and checked by checksum: the tokens, the order in which the
pieces of text are read, and the first weights. The order is shuffled on the processor with a
fixed seed, the weights are made on the processor before they go to the card, and the random
numbers for the sampled text are drawn on the processor.

Not the same: the arithmetic. Different cards run different routines for the same operation, and
they round differently. Even one card does not repeat itself exactly: some operations add up
numbers in an order that changes from run to run. Rounding differences grow during training, so
two runs drift apart, slowly.

So "the same result" here means:

1. the held-out loss after the last step differs by no more than 0.03 nats between any two cards
   (two runs on one card: 0.02, part C);
2. every loss level is first reached at the same evaluation on every card, or at the neighbouring
   one;
3. the written samples are **not** expected to match word for word. How many tokens of each
   sample agree between two runs is recorded, without an expectation.

If part C is not approved, a difference between cards can be reported but not judged.

## Why it is done this way

- **A fixed budget of text, not a time limit**: every card does the same work, so the times can be
  compared and so can the losses.
- **Under one pass over the text.** No piece is read twice, so the loss on the text being read is
  itself an honest measurement, and the model cannot learn the stories by heart.
- **The same number of sequences per step on every card**, although the largest card could take
  far more. Otherwise the cards would not train the same model. What a larger step would do is in
  the timed pieces.
- **The tokens are loaded onto the card once**, and each step cuts its sequences there. The
  processor cores then do nothing during training, so a slow step is the card's own.
- **The main run comes first in the job, the timed pieces after it.** A timed piece is not started
  with less than 10 minutes of the job left.
- **The H200 is a part of its own**, as in the size module: it is the expensive card and waits
  longest in the queue.

## What is expected, so that the result can be compared with it

Also in the plan file; the report will print each range next to what was measured.

| | A40 | A100 | H200 |
|---|---|---|---|
| Tokens in the training file, million | 440 to 540 | 440 to 540 | 440 to 540 |
| Loss at the first step (ln 8192 = 9.01) | 8.9 to 9.2 | 8.9 to 9.2 | 8.9 to 9.2 |
| Training speed in the main run, thousand tokens a second | 120 to 500 | 200 to 1000 | 250 to 2500 |
| The same, against the next smaller card |  | 1.6 to 2.2 | 1.2 to 2.6 |
| Card busy during the main run, % of the time | 90 to 100 | 90 to 100 | 50 to 100 |
| Peak memory in the main run, GiB | 3 to 14 | 3 to 14 | 3 to 14 |
| Mixed precision against 32-bit, both compiled, times as fast | 1.5 to 3.5 | 1.5 to 3.5 | 1.3 to 3.5 |
| Compiled against not compiled, mixed precision, times as fast | 1 to 1.5 | 1 to 1.5 | 1 to 1.5 |
| 16 sequences a step against 64, times as fast | 0.4 to 0.95 | 0.4 to 0.95 | 0.4 to 0.95 |
| 256 sequences a step against 64, times as fast | 1 to 1.4 | 1 to 1.4 | 1.05 to 2.2 |
| Held-out loss after the last step, nats per token | 1.2 to 1.8 | 1.2 to 1.8 | 1.2 to 1.8 |
| Lowest of the five loss levels that is reached | 1.5 to 2 | 1.5 to 2 | 1.5 to 2 |
| Largest difference in that loss between two cards | 0 to 0.03 | 0 to 0.03 | 0 to 0.03 |
| Part C: difference in that loss between two runs on the A40 | 0 to 0.02 |  |  |
| Part D: difference in that loss between 32-bit and mixed, A40 | 0 to 0.03 |  |  |

Where the ranges come from:

- **Tokens:** the size of the file, divided by 3.6 to 4.4 characters per token. The run needs
  393 million.
- **Speed:** the widest range, because nothing like it has been measured here. The fine-tuning
  module measured about 2,500 tokens per second on the A40 for a model with 300 times as many
  weights in its layers, with a method (LoRA) that by a rough count does about two thirds of the
  work of full training. Scaled by size that gives about 500,000, which is the upper end: a small
  model does not use a card as well as a large one.
- **Between cards:** in the fine-tuning module the A100 was 1.7 to 2.1 times as fast as the A40,
  and the H200 2.4 to 2.6 times as fast as the A100 where the card was the limit and 1.6 to 2.0
  times where it was not. For a model this small the H200 should gain less.
- **Precision, compiling, size of a step:** general experience with these cards, not measurement.
- **Memory:** the saved values of 8 layers for 32,768 tokens, and the scores for 8,192 tokens at every
  position. With 256 sequences it is about four times as much; if that does not fit on the A40 or
  the A100, the cell is recorded as out of memory.
- **Loss:** the paper's 1.20 for the same width and depth is a floor: it had far more training and
  another tokenizer, so the two numbers are not the same quantity. The upper end is a guess.
  The report also gives the loss per character of text, which does not depend on the tokenizer.
- **Agreement between runs:** a guess from how such runs usually behave. Part C measures it.

These are expectations, not results. Nothing here is on the site or in the README tables until it
has been measured.

## Time and allocation estimate

Charge per GPU hour as read from the partitions' settings on 2026-12-18: A40 0.5 SU (`gpuA40x4`),
A100 1.0 SU (`gpuA100x4`), H200 3.0 SU (`gpuH200x8`) or 6.0 SU (`gpuH200x8-interactive`, at most
one hour per job). Earlier jobs were charged for the GPU only. Times follow from the middle guess
of the speed; the fifth column shows what the lowest guess would mean, and every time limit covers
it.

| Part | Job | Partition | Expected time | If the card is as slow as the lowest guess | Expected | Time limit | At the limit |
|---|---|---|---|---|---|---|---|
| A | prepare | `gpuA40x4` | 12 min | 12 min | 0.10 SU | 45 min | 0.38 SU |
| A | a40 | `gpuA40x4` | 43 min | 1 h 12 min | 0.35 SU | 2 h | 1.00 SU |
| A | a100 | `gpuA100x4` | 26 min | 46 min | 0.43 SU | 1 h 15 min | 1.25 SU |
| **A** | | | | | **0.88 SU** | | **2.62 SU** |
| B | h200 | `gpuH200x8` | 18 min | 39 min | 0.89 SU | 1 h | 3.00 SU |
| **B** | | | | | **0.89 SU** | | **3.00 SU** |
| C | a40-again | `gpuA40x4` | 35 min | 1 h 4 min | 0.29 SU | 1 h 30 min | 0.75 SU |
| **C** | | | | | **0.29 SU** | | **0.75 SU** |
| D | a40-32bit | `gpuA40x4` | 1 h 16 min | 2 h 30 min | 0.63 SU | 3 h | 1.50 SU |
| **D** | | | | | **0.63 SU** | | **1.50 SU** |
| **All four** | | | | | **2.70 SU** | | **7.88 SU** |
| with the H200 job in the dearer partition | | | | | 3.59 SU | | 10.88 SU |

From `python -m gpubench.train --show`.

- **The tokenizer job** needs no GPU. Whether this allocation can be used in a partition without
  GPUs has not been checked, so the estimate puts the job in the cheapest GPU partition. The other
  jobs of part A wait for it.
- **About the H200.** The size module's H200 job waited two days in `gpuH200x8` without starting
  and was cancelled at no charge; submitted to `gpuH200x8-interactive` it started after eight and
  a half hours. The table uses the cheaper partition. In the dearer one part B is expected at
  1.79 SU and costs 6.00 SU at the limit; the job fits its one hour even at the lowest guess
  of the speed. Which of the two to use is part of the decision on B.
- **Part D is only submitted when part A's A40 job is in.** Its timed piece with 32-bit arithmetic
  says how long D will take. If that is more than two and a half hours, D is not submitted and the
  question comes back.
- **Proposed ceiling for the module: 15 SU**, counted from `sacct` as charged. All four parts at
  their time limits, with the H200 in the dearer partition, come to 10.88 SU; the rest is room
  for one job that fails and is submitted again. **At 8 SU the work stops for a report.**
- Nothing is submitted a second time without asking. A job that ends early is looked at first.

## To check first when the results arrive

A job ends by itself, with exit code 3, when one of the first four fails:

- The loss of the first step is between 8.9 and 9.2. A model that knows nothing gives
  ln 8,192 = 9.01.
- The held-out loss at step 1,000 is under 4. Otherwise the settings do not train, and the rest
  of the run would be paid for nothing.
- No loss is infinite or not a number.
- The environment is unpacked and imported within 10 minutes each, the token file is read within
  10 minutes, and no 15 minutes pass without a step.
- The token file has at least 393,216,001 tokens (the tokenizer job says so before any
  training job starts), and its checksum is the same in every job.
- The checksums of the first weights and of the order of the text are the same on every card.
- The model has 29,676,544 weights.
- How busy the card was during the main run. Under 90 % the card was not the limit, and the time
  says less about the card.
- The timed piece with the main run's setting agrees with the main run's own speed.
- The samples are read by a person before anything is said about them.

## What was written after the approval

When the plan was written, the code held the model, the count of its weights, the order of the
text, the learning rate and the plan's arithmetic and tables. Written since, and tested on a
laptop with a toy-sized model and a made-up text:

- `gpubench/train_text.py`: the tokenizer and the two token files, with counts and checksums;
- `gpubench/train_run.py`: the main run with its records and stop rules, the evaluations, the
  samples, the timed pieces;
- `cluster/slurm/setup_train.sh` (the download, on a login node) and
  `cluster/slurm/job_train.sbatch` (the job).

All of it is written for this repository. Four things were settled while writing, none of which
the plan had fixed:

- **The first weights are drawn with numpy, not with PyTorch.** numpy promises the same random
  numbers on every machine; PyTorch does not promise that for two different processors. The
  checksum of the first weights is recorded in every job.
- **Weight decay is applied to tables and matrices, not to biases and normalisations**, which is
  the usual way.
- **"32-bit" means plain 32-bit arithmetic**: the faster, less exact 32-bit mode that these cards
  offer (TF32) stays off.
- **The tokenizer job also runs a few steps of everything on its card** (40 steps of the main run,
  two evaluations, the samples, every timed cell for 8 steps), so that a mistake in the code costs
  minutes of the cheapest job and not a run on every card. Nothing of that trial is a measurement.

Each job compiles for itself: no compiled code is taken over from an earlier job on the same node.
The whole held-out text is evaluated twice after the last step, in the run's own arithmetic and in
32 bits, so that part D compares two models and not two ways of evaluating.

## Limits, stated beforehand

- **One run per card**, and one seed. Part C is the only repeat, and it is on one card.
- **One GPU.** Several at once is module B7.
- **A small model says little about large ones.** This model uses a fraction of each card's
  memory, and what limits its speed need not be what limits a model a thousand times its size.
  The fine-tuning module is the one that trained a 7B model, for 20 steps.
- **One text, one tokenizer, one set of settings, none of them tuned.** A better learning rate
  would reach every loss sooner on every card.
- **The loss is a number about this text.** It says how well the model predicts simple stories.
  The samples are there to be read, and no score is given to them.
- **Time to a loss between cards is mostly step time**, as said at the top.
- **No price in money.** These cards are not rented by the hour in this project.

## Open points for the decision

1. Which parts: A alone, or with B, C, D.
2. For B: the cheaper partition with a long wait, or the dearer one.
3. The text: TinyStories as proposed, or WikiText-103 if text written by GPT-3.5 and GPT-4 is not
   wanted.
4. The ceiling of 15 SU and the report at 8 SU.
