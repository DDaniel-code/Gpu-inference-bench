# Fine-tuning records

What `python -m gpubench.finetune` wrote, one directory per card, as described at the top of
`gpubench/finetune.py`. The plan and what was expected beforehand: [docs/PLAN_FINETUNE.md](../../docs/PLAN_FINETUNE.md).

**So far one card of three is measured: the A100 (40 GB).** The A40 and H200 jobs are waiting in
the queue. There is no summary table, figure or page for this module yet; they are made when all
three cards are in.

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
