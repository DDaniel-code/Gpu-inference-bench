# Compression records

What `cluster/slurm/job_compress.sbatch` wrote: the same model (Qwen2.5-7B-Instruct) served by
vLLM 0.34.0 with 16-bit weights and with the maker's 8-bit and 4-bit GPTQ weights, one directory
per card. The plan and what was expected beforehand:
[docs/PLAN_COMPRESS.md](../../docs/PLAN_COMPRESS.md). Each directory holds the records of
`gpubench.runner` and a `report.md` / `report.json` made from them by
`python -m gpubench.compress --run results/raw_compress/<card>`.

**Both cards are measured, one run each (2026-12-18): the A40 (48 GB) and the A100 (40 GB).**
[The page](https://ddaniel-code.github.io/Gpu-inference-bench/compress.html) shows the same records as charts
(`scripts/build_compress.py`; it states memory in GB of 10^9 bytes, this file in GiB).

## In short

- **Memory.** The weights take 14.29 GiB at 16 bit, 8.33 GiB at 8 bit and 5.29 GiB at 4 bit, on
  both cards. The server gives the memory it saves to the room for conversations.
- **Speed.** With one request at a time the compressed model is 1.6 to 3.0 times as fast. The
  gain shrinks as more requests are served at once, and with long prompts and 16 requests at once
  the 8-bit model is slower than the 16-bit one on both cards.
- **Answers.** No loss of right answers was seen on the 450 questions. The 4-bit model does answer
  differently: 18 questions changed between right and wrong on the A40, about as many in each
  direction.

## Checked first

The three checks the plan names:

1. **The same work.** Every text was cut into the same number of tokens for all three variants:
   610 texts per card (the 450 questions and the 160 prompts of the speed measurement), none cut
   differently. Every speed request returned 128 output tokens.
2. **The same routine on both cards.** The server's log names `MarlinLinearKernel` for the 8-bit
   and the 4-bit weights on the A40 and on the A100.
3. **Nothing failed, one job per card.** 864 speed requests and 900 questions per variant and
   card, no failed request, no reply that could not be read as a letter. The three variants of a
   card ran in one job, one after another, with the same server settings.

The 16-bit baseline of these runs repeats the published serving runs of the same cards
(`results/raw/`): every speed within 1.1 %, and on the A40 the same 450 letters.

## Memory

| | 16 bit | 8 bit | 4 bit |
|---|---|---|---|
| Weights in memory, GiB | 14.29 | 8.33 | 5.29 |
| Saved, GiB | | 5.96 | 9.00 |
| A40: room for conversations, tokens | 455,680 | 559,104 | 615,424 |
| A40: the same in GiB | 24.34 | 29.86 | 32.87 |
| A100: room for conversations, tokens | 371,712 | 475,136 | 531,456 |
| A100: the same in GiB | 19.85 | 25.38 | 28.38 |

**The room of the baseline is not compared like for like in these runs.** The 16-bit server found
its compiled graph on disk from an earlier run and set 0.53 GiB of working memory aside. The
compressed models were started for the first time, compiled their graph and set 1.03 GiB aside.
The published first start of the 16-bit model on the same cards had 447,488 tokens of room on
the A40 and 364,544 on the A100 (`results/summary/stages.csv`). Against those, the room grows by
111,616 tokens (25 %) at 8 bit and 167,936 tokens (38 %) at 4 bit on the A40, and by 110,592
(30 %) and 166,912 (46 %) on the A100. In memory that is 5.9 to 6.0 GiB and 8.9 to 9.0 GiB:
what the weights save.

The card is as full as before. The server takes 90 % of it in every case (`nvidia-smi` shows
about 40 GiB in use on the A40 and 36 GiB on the A100 for all three variants); only the split
between weights and room for conversations changes.

## Speed

Output tokens a second of all requests together, as a multiple of the 16-bit baseline of the same
job. Three repeats per cell; the repeats lie within 1.4 % of each other in every cell.

| Prompt / requests at once | 8 bit, A40 | 8 bit, A100 | 4 bit, A40 | 4 bit, A100 |
|---|---|---|---|---|
| short / 1 | 1.88 | 1.59 | 3.00 | 2.23 |
| short / 4 | 1.82 | 1.47 | 2.88 | 2.04 |
| short / 16 | 1.56 | 1.30 | 2.33 | 1.73 |
| short / 32 | 1.29 | 1.18 | 1.83 | 1.49 |
| short / 64 | 1.08 | 0.98 | 1.44 | 1.15 |
| long / 1 | 1.42 | 1.24 | 2.07 | 1.63 |
| long / 16 | 0.83 | 0.77 | 1.07 | 0.92 |

The measured speeds (output tokens a second):

| Prompt / requests at once | A40: 16 bit | 8 bit | 4 bit | A100: 16 bit | 8 bit | 4 bit |
|---|---|---|---|---|---|---|
| short / 1 | 35 | 67 | 106 | 81 | 128 | 180 |
| short / 4 | 135 | 246 | 388 | 319 | 469 | 650 |
| short / 16 | 471 | 737 | 1,100 | 1,096 | 1,430 | 1,900 |
| short / 32 | 849 | 1,098 | 1,556 | 1,852 | 2,194 | 2,767 |
| short / 64 | 1,317 | 1,426 | 1,893 | 2,824 | 2,766 | 3,260 |
| long / 1 | 28 | 40 | 58 | 63 | 78 | 102 |
| long / 16 | 102 | 84 | 109 | 230 | 176 | 211 |

- The gain is largest with one request at a time and on the slower card. With one request at a
  time on the A40 the speed rises about as much as the weights shrink (the weights are 1.7 and
  2.7 times smaller, the speed 1.9 and 3.0 times higher). That fits a card that spends its time
  reading the weights when it serves one request; the runs do not test this explanation.
- With long prompts and 16 requests at once the 8-bit model is 17 % slower on the A40 and 23 %
  slower on the A100. The 4-bit model is 7 % faster on the A40 and 8 % slower on the A100.
- At short / 64 on the A100 the 8-bit model shows no clear difference (0.98).

## Answers

450 questions, each asked twice per variant. The comparison is per question against the 16-bit
answers of the same job. "Lost" is right before and wrong after, "gained" the opposite.

| Card | Variant | Right, 16 bit | Right, compressed | Lost | Gained | Net loss | Interval, points | p | Letters changed |
|---|---|---|---|---|---|---|---|---|---|
| A40 | 8 bit | 387 | 386 | 2 | 1 | 1 | -0.8 to 1.2 | 1.000 | 3 |
| A40 | 4 bit | 387 | 389 | 8 | 10 | -2 | -2.6 to 1.7 | 0.815 | 22 |
| A100 | 8 bit | 388 | 386 | 2 | 0 | 2 | -0.4 to 1.3 | 0.500 | 3 |
| A100 | 4 bit | 388 | 388 | 9 | 9 | 0 | -2.2 to 2.2 | 1.000 | 21 |

- **No loss was seen.** On the A40, the card the plan judges answers on, a loss of more than 1.2
  points at 8 bit and more than 1.7 points at 4 bit is excluded by the interval. A smaller loss is
  not excluded: 450 questions cannot show it.
- **The 4-bit model is not the same model.** It changed 22 of 450 letters on the A40 and 18
  questions between right and wrong. The same model asked twice changed at most 2 letters, and
  the six cards of the serving runs differed in at most 6. The changes are the same on both
  cards: 8 lost and 9 gained questions are shared.
- The 8-bit model changed 3 letters, which is inside what the 16-bit model does by itself between
  cards.
- Asked twice, the answers changed by themselves in 0 (16 bit), 1 (8 bit) and 0 (4 bit) of 450
  questions on the A40 and in 2, 0 and 1 on the A100.

## Against what was expected

The ranges were written into `configs/plan_compress.yaml` before the runs.

| What | Expected | A40 | A100 | |
|---|---|---|---|---|
| Weights, 8 bit, GiB | 8.1 to 8.7 | 8.33 | 8.33 | as expected |
| Weights, 4 bit, GiB | 5.0 to 5.7 | 5.29 | 5.29 | as expected |
| Speed, 8 bit, short / 1 | 1.2 to 1.6 | 1.88 | 1.59 | A40 faster than expected |
| Speed, 4 bit, short / 1 | 1.6 to 2.2 | 3.00 | 2.23 | both faster than expected |
| Speed, 8 bit, short / 64 | 0.9 to 1.4 | 1.08 | 0.98 | as expected |
| Speed, 4 bit, short / 64 | 0.9 to 1.6 | 1.44 | 1.15 | as expected |
| Speed, 8 bit, long / 16 | 0.7 to 1.2 | 0.83 | 0.77 | as expected |
| Speed, 4 bit, long / 16 | 0.7 to 1.3 | 1.07 | 0.92 | as expected |
| Net loss, 8 bit, questions | -4 to 5 | 1 | 2 | as expected |
| Net loss, 4 bit, questions | 0 to 13 | -2 | 0 | A40 below the range: no loss at all |

Wrong beforehand: how much faster one request at a time becomes, and that 4 bit would cost right
answers.

## Not covered

- One run per card and one way of compressing (GPTQ, the maker's own files). Other methods and
  other models can behave differently.
- Multiple-choice questions with one letter as the answer. Long written answers were not judged.
- The room for conversations of a second start of the compressed models, which should be about
  0.5 GiB larger than here (see Memory).
- Speed is throughput at a fixed number of requests at once. Waiting times under arriving traffic
  were not measured for the compressed models.

## Cost

| Card | Job ran | Charged | Expected | Limit |
|---|---|---|---|---|
| A40 | 25 min 50 s | 0.22 SU | 0.4 SU | 1.0 SU |
| A100 | 15 min 05 s | 0.25 SU | 0.6 SU | 1.5 SU |

Unpacking the environment onto the node's own disk took 34 s in both jobs.

## Files

`<card>/<variant>__vllm/` holds `cells.jsonl`, `repeats.jsonl`, `requests.jsonl`, `samples.jsonl`,
`quality.jsonl` and `quality_pass2.jsonl` (the two rounds of questions), `stage.json` and the
server's log. In the logs the project directory is written `<root>`, the home directory `<home>`
and the temporary directory `<tmp>`. The reports here were made with the program of this commit,
which also states how each server got its compiled graph; the figures are those of the reports
the jobs wrote.
