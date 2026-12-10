# Fine-tuning records

What `python -m gpubench.finetune` wrote, one directory per card, as described at the top of
`gpubench/finetune.py`. The plan and what was expected beforehand: [docs/PLAN_FINETUNE.md](../../docs/PLAN_FINETUNE.md).

**So far two cards of three are measured: the A100 (40 GB) and the H200 (141 GB).** The A40 job
is waiting in the queue. There is no summary table, figure or page for this module yet; they are
made when all three cards are in.

These records say what one training step costs in time and memory. They do not say that the
settings train well, and for full fine-tuning they say the opposite (see the H200 below).

## a100/ (2026-12-10, 03:54 to 03:56 UTC)

Qwen2.5-7B, weights in bf16, 3 warm-up and 20 timed steps per cell. Tokens per second is the
tokens in one step divided by the median step time.

| Method | Batch x tokens | Seconds per step | Training tokens per second | Peak memory (PyTorch) |
|---|---|---|---|---|
| LoRA | 1 x 512 | 0.115 | 4,443 | 18.1 GiB |
| LoRA | 4 x 512 | 0.388 | 5,280 | 29.4 GiB |
| LoRA | 1 x 2048 | 0.403 | 5,088 | 29.4 GiB |
| QLoRA (4-bit) | 1 x 512 | 0.237 | 2,164 | 12.3 GiB |
| QLoRA (4-bit) | 4 x 512 | 0.749 | 2,736 | 27.0 GiB |
| QLoRA (4-bit) | 1 x 2048 | 0.849 | 2,411 | 27.0 GiB |

Out of memory, recorded as `oom` in `cells.jsonl`:

- LoRA and QLoRA: 16 x 512, 4 x 2048 and 16 x 2048 (8,192 tokens per step or more).
- Full fine-tuning: every cell, the smallest (1 x 512) included. The model loads (14.2 GiB) and the
  first step does not fit.

What the plan expected and what came out: full fine-tuning does not fit in 40 GB (expected). QLoRA
needs less memory than LoRA and is about half as fast per step (expected in direction). LoRA was
expected to fail only at 16 x 2048; it also fails at the two cells with 8,192 tokens per step.

**About the loss.** `loss_first` and `loss_last` are the losses of the first and the last timed
step. Every step trains on a different piece of text, so the two are not comparable: in both
1 x 512 cells the last is higher than the first. These records therefore do not show by themselves
that the steps train. The unit test does, on a tiny model; a check on a fixed batch before and
after each cell is not part of this module yet.

## h200/ (2026-12-10, 17:11 to 17:15 UTC)

The same plan and program (`c2c04ea`). Before the three stages 0, 64 and 64 MiB were allocated on
the card.

| Method | Batch x tokens | Seconds per step | Training tokens per second | Peak memory (PyTorch) |
|---|---|---|---|---|
| LoRA | 1 x 512 | 0.073 | 6,998 | 18.1 GiB |
| LoRA | 4 x 512 | 0.153 | 13,387 | 29.4 GiB |
| LoRA | 16 x 512 | 0.575 | 14,247 | 74.5 GiB |
| LoRA | 1 x 2048 | 0.157 | 13,051 | 29.4 GiB |
| LoRA | 4 x 2048 | 0.593 | 13,821 | 74.5 GiB |
| QLoRA (4-bit) | 1 x 512 | 0.121 | 4,236 | 12.3 GiB |
| QLoRA (4-bit) | 4 x 512 | 0.300 | 6,829 | 27.1 GiB |
| QLoRA (4-bit) | 16 x 512 | 1.093 | 7,492 | 86.1 GiB |
| QLoRA (4-bit) | 1 x 2048 | 0.360 | 5,690 | 27.1 GiB |
| QLoRA (4-bit) | 4 x 2048 | 1.304 | 6,282 | 86.1 GiB |
| Full | 1 x 512 | 0.126 | 4,068 | 71.2 GiB |
| Full | 4 x 512 | 0.249 | 8,234 | 71.2 GiB |
| Full | 16 x 512 | 0.752 | 10,892 | 104.9 GiB |
| Full | 1 x 2048 | 0.254 | 8,065 | 71.2 GiB |
| Full | 4 x 2048 | 0.771 | 10,630 | 104.9 GiB |

Out of memory: 16 x 2048 (32,768 tokens per step) for all three methods.

- Full fine-tuning fits, as the plan expected for the largest card only. Its smallest cell already
  needs 71.2 GiB: the weights, their gradients and two more copies for the optimizer.
- With the same number of tokens in a step the peak memory is the same on both cards (LoRA
  4 x 512: 29.4 GiB on each), and the H200 does the step 2.5 times as fast.
- At 1 x 512 the card is not the limit for LoRA: it was busy 27 % of the time (`gpu_util_mean`).
- At 8,192 tokens per step QLoRA has the higher peak (86.1 GiB against 74.5 for LoRA), the
  opposite of the smaller cells. This is one run and has not been looked into.
- **Full fine-tuning with these settings damages the model.** After three warm-up steps the first
  timed loss is 4.79, where LoRA on the same text has 1.73, and four of the five cells end with a
  loss above 3.1. The learning rate is the one chosen for LoRA (1e-4) and everything is in 16
  bits. The step times and the memory are what such a step costs; they are not a recipe for
  training all the weights.

## _disturbed/a100-first/ (2026-12-10, 02:50 to 02:52 UTC): full fine-tuning measured on a card that was not empty

The same plan one hour earlier, with the program as it was before commit `5cb2ffa`. After the QLoRA
stage the 4-bit model was not freed: `nvidia-smi` showed 6,005 MiB in use between the stages
instead of about 570 MiB, and the full fine-tuning stage started with 17.4 GiB allocated instead of
14.2. Its memory numbers are not the card's. The LoRA and QLoRA stages started from an empty card;
their step times agree with the later run within 0.8 % in every cell. The later run records what is
allocated before each stage (`allocated_before_mib` in `stage.json`: 0, 16 and 16 MiB).

`env.json` in this directory lists two calls: the first is a job that waited an hour for files on
shared storage and was cut off before its first step
([what happened](../../cluster/slurm/README.md#fine-tuning-measurement)).
