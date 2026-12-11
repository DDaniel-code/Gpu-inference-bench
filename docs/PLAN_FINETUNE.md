# Fine-tuning module: plan and cost estimate (written 2026-12-06, before any job was submitted)

**Question.** What does it cost to fine-tune the same 7B model that the serving benchmark uses:
how long does a training step take on each card, how many tokens per second is that, how much
memory does it need, and which combinations of method and batch do not fit at all? And how does
that compare with serving on the same card?

## What runs

| | |
|---|---|
| GPUs | A40 48 GB, A100 40 GB, H200 141 GB: one GPU and 4 CPU cores per job on NCSA Delta. No AWS cards, so no cost per token in this module |
| Model | Qwen2.5-7B-Instruct, the pinned revision of `configs/models.yaml`, weights in bf16 |
| Methods | LoRA (rank 16 on the four attention projections), QLoRA (the same with the model stored in 4 bits, NF4), full fine-tuning (every weight, AdamW, weights and optimizer state in bf16) |
| Cells | batch size 1 / 4 / 16 at 512 and at 2048 tokens per sequence, for every method: 18 cells per card |
| Per cell | 3 untimed warm-up steps, then 20 timed steps; a step is forward, backward and optimizer update |
| Data | fixed batches cut from `data/corpus` (the text of the serving prompts), every sequence exactly full length |
| Recorded | seconds per step (median, mean, min, max), training tokens per second, peak memory (PyTorch and `nvidia-smi`), GPU utilisation and power, loss of every step; a cell that runs out of memory is recorded as such |

Plan file: `configs/plan_finetune.yaml`. Runner: `python -m gpubench.finetune`. Environment:
`cluster/slurm/setup_finetune.sh` builds a second environment with the serving runs' package
versions plus `peft` 0.22.0 and `bitsandbytes` 0.50.2; the serving environment is not changed.

## What is expected, so that the result can be compared with it

- Full fine-tuning needs the weights four times (weights, gradients, two AdamW moments): about
  61 GB before any activation. It should fit only on the H200 and be recorded as out of memory on
  the A40 and the A100.
- LoRA keeps the 15 GB of weights and adds activations that grow with batch size times sequence
  length, so the largest cells (16 x 2048 tokens) should run out of memory on the 40 and 48 GB cards.
- QLoRA should need the least memory and be slower per step than LoRA.

These are expectations, not results. Nothing here is on the site or in the README tables until it
has been measured.

## Time and allocation estimate

Charge per GPU hour as billed for the serving runs: A40 0.5 SU, A100 2.0 to 3.0 SU, H200 6.0 SU
(interactive partitions; the estimate uses these, the higher rates).

| Job | Expected time | Expected | Time limit | At the limit |
|---|---|---|---|---|
| A40 | 40 min | 0.3 SU | 75 min | 0.6 SU |
| A100 | 30 min | 1.5 SU | 60 min | 3.0 SU |
| H200 | 25 min | 2.5 SU | 45 min | 4.5 SU |
| **Sum** | | **4.3 SU** | | **8.1 SU** |

With every job submitted twice (one complete repeat) the limit is 16.2 SU. The module's budget is
30 SU; if a third round were needed, that is decided before submitting it.

**Spent: 2.6 SU; all three cards are measured.**

- 2.0 SU, no measurement: the first A100 job ran its full 60 minutes waiting for files on shared
  storage and was cut off before the first training step
  ([what happened and what changed](../cluster/slurm/README.md#fine-tuning-measurement)). Jobs now
  stop at the first step that exceeds its own limit (10 minutes each for unpacking the environment,
  importing it and reading the weights, 15 minutes without progress after that) instead of at the
  job's time limit.
- 0.1 SU each: two complete A100 runs of 2 minutes 51 seconds. The first was set aside because the
  program left one model on the card while it measured the next; the second is the result
  ([records](../results/raw_finetune/README.md)).
- 0.4 SU: the H200 run, 4 minutes 6 seconds.
- 0.03 SU: the A40 run, 3 minutes 49 seconds.

The whole plan takes 3 to 4 minutes on every card, not the 25 to 40 that were
expected, so the time limits in the table above are far more than the jobs need.

Against what was expected above: full fine-tuning fits on the H200 and not on the A100 (expected);
its smallest cell needs 71 GiB where the estimate for the four copies of the weights was 61 GB.
The largest cell, 16 x 2048 tokens, does not fit on the H200 either, for any of the three methods
(not expected). On the A40 and the A100, LoRA and QLoRA fail from 8,192 tokens per step on, not
only in the largest cell (not expected). QLoRA is slower per step than LoRA on every card
(expected) and needs less memory in the cells that fit on the two smaller cards (expected).

## Not covered

- The quality of the fine-tuned model. The loss of every step is recorded, but each step uses
  different text, so the records of a run do not show by themselves that the steps train (seen in
  the first results: [records](../results/raw_finetune/README.md)).
- Gradient checkpointing, 8-bit optimizers, fp32 optimizer state, more than one GPU. Each would
  change memory and speed and is a separate measurement.
- Data loading and tokenisation time: the batches are prepared before the timed steps.
