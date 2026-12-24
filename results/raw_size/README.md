# Size records

What `cluster/slurm/job_size.sbatch` wrote: one family of models, Qwen2.5 Instruct, in several
sizes, served by vLLM 0.34.0 with the same settings, one model after the other in one job per card.
The plan and what was expected beforehand: [docs/PLAN_SIZE.md](../../docs/PLAN_SIZE.md). Each
directory holds the records of `gpubench.runner` and a `report.md` / `report.json` made from them
by `python -m gpubench.size --run results/raw_size/<part>/<card> --plan configs/<plan>.yaml`.

| Directory | Part of the plan | Models | Plan file | Cards |
|---|---|---|---|---|
| `16bit/a40/`, `16bit/a100/` | A | 0.5B, 1.5B, 7B, 14B with 16-bit weights | `configs/plan_size.yaml` | A40 (48 GB), A100 (40 GB) |
| `16bit/h200/` | B | 7B, 14B, 32B with 16-bit weights | `configs/plan_size_h200.yaml` | H200 (141 GB) |
| `4bit/` | C | 7B, 14B, 32B with the maker's 4-bit GPTQ weights | `configs/plan_size_4bit.yaml` | A40, A100 |

**All three parts are measured, one run per card (2026-12-22 to 2026-12-24, UTC): five jobs.** They
are explained as a page: [a smaller or a larger model](https://ddaniel-code.github.io/Gpu-inference-bench/size.html).

Memory is in GiB (2^30 bytes), as the server's log states it. "Long conversation" means
6,400 tokens, the long prompt of the speed measurement with its answer.

## In short

- **Memory.** The weights take 0.93 / 2.98 / 14.29 / 27.57 GiB for 0.5B / 1.5B / 7B / 14B at 16 bits and
  5.29 / 9.38 / 18.14 GiB for 7B / 14B / 32B at 4 bits, the same on both cards. What the weights take is
  missing from the room for conversations: the 14B model at 16 bits leaves room for
  8 long conversations at once on the A40 and 4 on the A100, where the 7B model has 69 and 56.
  The 32B model at 16 bits takes 61.04 GiB and fits only on the H200, where it leaves room for 38
  long conversations (7B: 316, 14B: 80).
- **Speed.** Twice the parameters, about half the speed: 14B writes at 0.48 to 0.55 of the
  7B speed with short prompts at 16 bits and at 0.48 to 0.57 at 4 bits; 32B at 4 bits writes at
  0.22 to 0.31 of the 7B speed, and 32B at 16 bits on the H200 at 0.23 to 0.26 (14B there: 0.48 to 0.55). The small models are not faster by as much as they are smaller,
  and by how much depends on the card: 0.5B is 8.0 to 9.8 times as fast as 7B on the A40 and
  5.0 to 7.4 times on the A100.
- **Answers.** 188 / 340 / 387 / 400 of 450 right for 0.5B / 1.5B / 7B / 14B at 16 bits on the A40
  (187 / 341 / 388 / 400 on the A100), 387 / 399 / 414 for 7B / 14B / 32B at 16 bits on the H200, and 388 / 393 / 418 for
  7B / 14B / 32B at 4 bits on both cards.
  The steps 0.5B to 1.5B, 1.5B to 7B and 14B to 32B (at 4 bits and at 16 bits) are gains that 450
  questions show. The 0.5B
  number is not only knowledge: in 116 (A40) and 115 (A100) of its 450 replies it began to explain
  and gave no letter, which counts as wrong. Every other model gave a letter every time. **The step
  from 7B to 14B is not:** 2.9 and 2.7 points at 16 bits on the A40 and the A100, 2.7 on the H200, 1.1 points
  at 4 bits, each with an interval that includes no gain. The plan said beforehand that 450 questions would probably not separate
  these two.
- **The cards agree** in every conclusion above. The 14B and 32B models gave the same 450 letters
  on the A40 and on the A100; on the H200 the 14B model gave 2 other letters.
- **32B at 16 bits against 32B at 4 bits** (across cards and jobs, not a planned comparison):
  414 right at 16 bits on the H200, 418 at 4 bits on the A40 and the A100. No difference that 450
  questions show.
- **The 7B speeds on the H200 are 1.1 to 6.1 % below the published H200 run** of 2026-12-04. The ratios
  between the sizes come from one job and do not depend on that; the speeds themselves should not
  be mixed with those in `results/raw/h200/` (see "Checked first", 1).
- **Against the expectations:** 73 of 77 ranges written down beforehand hold, among them all 13 of
  part B. The 4 that do not are the same two on the A40 and the A100: 0.5B with one request at a time is a little faster than the
  range, and 1.5B answers more questions right than the range.

## Checked first

The checks the plan names (docs/PLAN_SIZE.md, "To check first when the results arrive"):

1. **The 7B model repeats what is published.** At 16 bits the room for conversations is
   447,488 tokens on the A40 and 364,544 on the A100, exactly as in `results/raw/`; every
   speed is within 1.3 % of the published one on the A40 and within 2.9 % on the A100 (the largest gap
   is long prompts with 16 at once on the A100, where the three published repeats lie 3 % apart); 387 and 388 answers are right. At 4 bits the room is
   615,424 and 531,456 tokens, exactly as in `results/raw_compress/`, and every speed is
   within 1.3 % of that run.
   **On the H200 the room repeats and the speeds do not.** The room is 2,022,400 tokens, exactly as
   in `results/raw/h200/`, and 387 answers are right, as there (1 letter differs). But every speed is
   lower than in that run: by 5.8 % (short / 1), 6.1 % (short / 4), 5.4 % (short / 16), 4.8 % (short / 32), 1.7 % (short / 64), 4.8 % (long / 1), 1.1 % (long / 16). The
   repeats within each run lie within 0.6 % of each other, so this is not scatter. Between the two
   runs lie 20 days, a new driver (595.71.05 then, 595.112.13 now) and a new kernel; the
   packages, the processor model and the partition are the same. The same driver change lies
   between the published A40 and A100 runs and this module's, and moved those speeds by at most
   2.9 %. Which of these, or which node, makes the difference on the H200 is not in the records:
   one job each. The ratios below are between models of the same job.
2. **Every server compiled its graph in the job.** All 17 servers; none found a graph from an
   earlier start. The rooms can be compared like for like.
3. **The same work.** Every text was cut into the same number of tokens for all models of a job:
   610 texts (the 450 questions and the 160 prompts of the speed measurement), none cut
   differently, also not by the 4-bit models, which bring their own tokenizer files.
4. **Nothing failed, one job per card and part.** 864 speed requests and 900 questions per model and card,
   no failed request, every speed request returned 128 output tokens. Each job was started once.
   **One model did not always answer in the form asked for:** 0.5B gave no letter in 116 of 450
   replies on the A40 and 115 on the A100 (see "Right answers" of part A). All other models gave a
   letter to every question in both rounds.
5. **How many long conversations fit** is in the tables below and in the reports. Where the room
   holds fewer than the 16 that the cell "long prompts, 16 at once" sends, the others wait their
   turn, and that cell measures a full card, not 16 at once. That is so for 14B at 16 bits
   (8 on the A40, 4 on the A100) and for 32B at 4 bits (12 and 9). On the H200 every
   size holds more than 16: 80 for 14B, as worked out, and 38 for 32B, one fewer than the 39 worked
   out.
6. **Where the card was not the limit.** With the 0.5B model on the A100 the card was busy less
   than 90 % of the time in 2 cells (short / 32: 66.7 %; short / 64: 84.2 %). There something in
   front of the card holds the speed back, and the ratio says less about the size of the model.
   They are marked * below. In every other cell of all three parts the card was busy at least 90 %.
7. **The same routine for the 4-bit weights on both cards:** the logs name `MarlinLinearKernel`
   for all three sizes.

## Part A: four sizes with 16-bit weights

### Memory

| | 0.5B | 1.5B | 7B | 14B |
|---|---|---|---|---|
| Weights in memory, GiB | 0.93 | 2.98 | 14.29 | 27.57 |
| A40: room for conversations, tokens | 3,305,472 | 1,339,392 | 447,488 | 54,272 |
| A40: the same in GiB | 37.83 | 35.77 | 23.9 | 9.94 |
| A40: long conversations at once | 516 | 209 | 69 | 8 |
| A40: room worked out beforehand, tokens | 3,247,131 | 1,318,385 | 447,488 | 57,732 |
| A100: room for conversations, tokens | 2,916,352 | 1,171,456 | 364,544 | 30,208 |
| A100: the same in GiB | 33.38 | 31.28 | 19.47 | 5.53 |
| A100: long conversations at once | 455 | 183 | 56 | 4 |
| A100: room worked out beforehand, tokens | 2,860,059 | 1,152,497 | 364,544 | 33,540 |

"Worked out beforehand" is the arithmetic of the plan (`python -m gpubench.size --fit`): what the
server may use, less the size of the weight files, less what the 7B server kept for itself. It
is 1.6 to 2.0 % too low for the two small models, whose servers set less working memory aside
(0.52 GiB, where 7B sets 1.04), and 6.0 % (A40) and 9.9 % (A100) too high for 14B, whose server
sets more aside (1.49 GiB). For 14B that is one long conversation fewer than worked out, on each card.

### Speed

Output tokens a second of all requests together, as a multiple of the 7B model of the same job.
Three repeats per cell. * marks cells where the card was busy less than 90 % of the time.

| Prompt / requests at once | 0.5B, A40 | 0.5B, A100 | 1.5B, A40 | 1.5B, A100 | 14B, A40 | 14B, A100 |
|---|---|---|---|---|---|---|
| short / 1 | 9.80 | 5.54 | 3.87 | 2.64 | 0.55 | 0.52 |
| short / 4 | 8.99 | 5.04 | 4.01 | 2.84 | 0.53 | 0.51 |
| short / 16 | 9.03 | 5.36 | 3.95 | 3.01 | 0.53 | 0.51 |
| short / 32 | 8.09 | 5.54 * | 3.54 | 3.00 | 0.50 | 0.51 |
| short / 64 | 7.97 | 5.75 * | 3.58 | 3.17 | 0.48 | 0.52 |
| long / 1 | 9.64 | 5.95 | 3.76 | 2.76 | 0.53 | 0.52 |
| long / 16 | 8.56 | 7.36 | 3.49 | 3.35 | 0.43 | 0.34 |

The measured speeds (output tokens a second):

| Prompt / requests at once | 0.5B, A40 | 1.5B, A40 | 7B, A40 | 14B, A40 | 0.5B, A100 | 1.5B, A100 | 7B, A100 | 14B, A100 |
|---|---|---|---|---|---|---|---|---|
| short / 1 | 347 | 137 | 36 | 20 | 446 | 213 | 81 | 42 |
| short / 4 | 1,214 | 541 | 135 | 72 | 1,606 | 905 | 318 | 163 |
| short / 16 | 4,264 | 1,867 | 472 | 250 | 5,835 | 3,283 | 1,089 | 553 |
| short / 32 | 6,904 | 3,018 | 854 | 423 | 10,144 | 5,493 | 1,833 | 930 |
| short / 64 | 10,542 | 4,741 | 1,323 | 639 | 15,988 | 8,805 | 2,778 | 1,446 |
| long / 1 | 269 | 105 | 28 | 15 | 371 | 172 | 62 | 32 |
| long / 16 | 888 | 362 | 104 | 44 | 1,632 | 744 | 222 | 76 |

### Right answers

| Card | Model | Right of 450 | Easy | Medium | Hard | Replies that were not a letter | Right when asked again | Letters that changed by themselves |
|---|---|---|---|---|---|---|---|---|
| A40 | 0.5B | 188 | 79 | 65 | 44 | 116 | 191 | 14 |
| A40 | 1.5B | 340 | 137 | 109 | 94 | 0 | 337 | 5 |
| A40 | 7B | 387 | 143 | 132 | 112 | 0 | 387 | 0 |
| A40 | 14B | 400 | 145 | 137 | 118 | 0 | 400 | 0 |
| A100 | 0.5B | 187 | 79 | 61 | 47 | 115 | 186 | 9 |
| A100 | 1.5B | 341 | 136 | 108 | 97 | 0 | 338 | 4 |
| A100 | 7B | 388 | 143 | 132 | 113 | 0 | 387 | 1 |
| A100 | 14B | 400 | 145 | 137 | 118 | 0 | 400 | 0 |

Each step, from a size to the next larger one, on the same 450 questions (exact sign test, three
steps, so each is tested at 0.0167; "seen" means the whole interval lies above zero):

| Card | From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Seen |
|---|---|---|---|---|---|---|---|---|---|---|
| A40 | 0.5B | 1.5B | 188 | 340 | 16 | 168 | 33.8 | 27.5 to 39.8 | 0.000 | yes |
| A40 | 1.5B | 7B | 340 | 387 | 11 | 58 | 10.4 | 6.1 to 14.7 | 0.000 | yes |
| A40 | 7B | 14B | 387 | 400 | 15 | 28 | 2.9 | -0.6 to 6.4 | 0.066 | no |
| A100 | 0.5B | 1.5B | 187 | 341 | 15 | 169 | 34.2 | 28.0 to 40.2 | 0.000 | yes |
| A100 | 1.5B | 7B | 341 | 388 | 13 | 60 | 10.4 | 6.0 to 14.8 | 0.000 | yes |
| A100 | 7B | 14B | 388 | 400 | 16 | 28 | 2.7 | -0.9 to 6.2 | 0.096 | no |

**The 0.5B model often does not answer with a letter.** The question asks for one letter and the
reply may be 16 tokens long. In 116 replies on the A40 and 115 on the A100 it began a sentence
("To determine which ...") and the 16 tokens ended before any letter. Those replies count as
wrong, as for every model in this project (`gpubench/quality.py`). Of the 334 and 335 replies that were a letter,
188 and 187 were right. So the step from 0.5B to 1.5B is partly a step in following the
instruction: 72 of the 168 questions gained on the A40, and 72 of 169 on the A100, are questions
where 0.5B gave no letter.

The two small models do not answer the same way twice: 0.5B changed 14 and 9 letters between the
two rounds, 1.5B 5 and 4, 7B 0 and 1, 14B none. Between the cards the first round differs in
13 letters for 0.5B, 8 for 1.5B, 1 for 7B and none for 14B.

## Part B: three sizes with 16-bit weights on an H200

The 32B model at 16 bits is larger than an A40 or an A100 holds. 7B and 14B were measured again
in the same job, so that the 32B numbers have a baseline from the same card and the same hour.

### Memory

| | 7B | 14B | 32B |
|---|---|---|---|
| Weights in memory, GiB | 14.29 | 27.57 | 61.04 |
| H200: room for conversations, tokens | 2,022,400 | 515,584 | 248,832 |
| H200: the same in GiB | 108.01 | 94.41 | 60.75 |
| H200: long conversations at once | 316 | 80 | 38 |
| H200: room worked out beforehand, tokens | 2,022,400 | 517,082 | 250,520 |

The arithmetic is 0.3 % too high for 14B and 0.7 % too high for 32B: for 32B one long conversation
fewer than worked out. The servers set 2.09 / 2.12 / 2.12 GiB of working memory aside.

### Speed

As a multiple of the 7B model of the same job. The card was busy at least 90 % of the time in
every cell, and every size has room for the 16 long conversations of the last row.

| Prompt / requests at once | 14B, H200 | 32B, H200 |
|---|---|---|
| short / 1 | 0.54 | 0.26 |
| short / 4 | 0.54 | 0.26 |
| short / 16 | 0.55 | 0.26 |
| short / 32 | 0.53 | 0.25 |
| short / 64 | 0.50 | 0.24 |
| long / 1 | 0.52 | 0.26 |
| long / 16 | 0.48 | 0.23 |

The measured speeds (output tokens a second):

| Prompt / requests at once | 7B, H200 | 14B, H200 | 32B, H200 |
|---|---|---|---|
| short / 1 | 207 | 112 | 55 |
| short / 4 | 794 | 428 | 209 |
| short / 16 | 2,791 | 1,536 | 738 |
| short / 32 | 4,920 | 2,609 | 1,245 |
| short / 64 | 7,856 | 3,924 | 1,901 |
| long / 1 | 167 | 88 | 43 |
| long / 16 | 664 | 320 | 153 |

With 16 long prompts at once 14B writes at 0.48 of the 7B speed here, where the A40 and the A100 gave
0.43 and 0.34: there the 14B model had no room for 16 long conversations and the others waited.

### Right answers

| Card | Model | Right of 450 | Easy | Medium | Hard | Replies that were not a letter | Right when asked again | Letters that changed by themselves |
|---|---|---|---|---|---|---|---|---|
| H200 | 7B | 387 | 143 | 131 | 113 | 0 | 388 | 1 |
| H200 | 14B | 399 | 145 | 137 | 117 | 0 | 399 | 0 |
| H200 | 32B | 414 | 149 | 140 | 125 | 0 | 414 | 0 |

Two steps, each tested at 0.025:

| Card | From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Seen |
|---|---|---|---|---|---|---|---|---|---|---|
| H200 | 7B | 14B | 387 | 399 | 16 | 28 | 2.7 | -0.7 to 6.0 | 0.096 | no |
| H200 | 14B | 32B | 399 | 414 | 10 | 25 | 3.3 | 0.4 to 6.3 | 0.017 | yes |

The step from 14B to 32B is seen at 16 bits as it was at 4 bits: 25 questions gained and 10 lost
(32 and 7 at 4 bits). Its p of 0.017 is under the 0.025 used here, but not by much. The step from
7B to 14B is not seen, for the third time.

## Part C: three sizes with 4-bit weights

### Memory

| | 7B | 14B | 32B |
|---|---|---|---|
| Weights in memory, GiB | 5.29 | 9.38 | 18.14 |
| A40: room for conversations, tokens | 615,424 | 153,600 | 80,896 |
| A40: the same in GiB | 32.87 | 28.12 | 19.75 |
| A40: long conversations at once | 96 | 24 | 12 |
| A40: room worked out beforehand, tokens | 615,770 | 157,169 | 82,209 |
| A100: room for conversations, tokens | 531,456 | 129,024 | 62,464 |
| A100: the same in GiB | 28.38 | 23.62 | 15.25 |
| A100: long conversations at once | 83 | 20 | 9 |
| A100: room worked out beforehand, tokens | 532,826 | 132,977 | 64,065 |

Here the arithmetic is within 3.0 % of the measured room for every size. The servers set
1.03 / 1.48 / 0.54 GiB of working memory aside for 7B / 14B / 32B, on both cards; why the largest model
gets the least is not in the log.

### Speed

As a multiple of the 4-bit 7B model of the same job. The card was busy at least 90 % of the time
in every cell.

| Prompt / requests at once | 14B, A40 | 14B, A100 | 32B, A40 | 32B, A100 |
|---|---|---|---|---|
| short / 1 | 0.55 | 0.57 | 0.27 | 0.31 |
| short / 4 | 0.53 | 0.57 | 0.26 | 0.30 |
| short / 16 | 0.51 | 0.54 | 0.25 | 0.27 |
| short / 32 | 0.50 | 0.52 | 0.24 | 0.26 |
| short / 64 | 0.48 | 0.51 | 0.23 | 0.25 |
| long / 1 | 0.50 | 0.54 | 0.25 | 0.27 |
| long / 16 | 0.47 | 0.48 | 0.22 | 0.22 |

The measured speeds (output tokens a second):

| Prompt / requests at once | 7B, A40 | 14B, A40 | 32B, A40 | 7B, A100 | 14B, A100 | 32B, A100 |
|---|---|---|---|---|---|---|
| short / 1 | 106 | 58 | 29 | 180 | 103 | 56 |
| short / 4 | 389 | 205 | 101 | 651 | 371 | 196 |
| short / 16 | 1,108 | 559 | 272 | 1,904 | 1,023 | 521 |
| short / 32 | 1,575 | 790 | 384 | 2,774 | 1,451 | 715 |
| short / 64 | 1,914 | 921 | 440 | 3,270 | 1,681 | 811 |
| long / 1 | 58 | 29 | 14 | 102 | 55 | 28 |
| long / 16 | 110 | 52 | 25 | 211 | 101 | 46 |

### Right answers

| Card | Model | Right of 450 | Easy | Medium | Hard | Replies that were not a letter | Right when asked again | Letters that changed by themselves |
|---|---|---|---|---|---|---|---|---|
| A40 | 7B | 388 | 145 | 130 | 113 | 0 | 388 | 0 |
| A40 | 14B | 393 | 143 | 134 | 116 | 0 | 392 | 1 |
| A40 | 32B | 418 | 149 | 143 | 126 | 0 | 418 | 0 |
| A100 | 7B | 388 | 145 | 130 | 113 | 0 | 388 | 0 |
| A100 | 14B | 393 | 143 | 134 | 116 | 0 | 394 | 1 |
| A100 | 32B | 418 | 149 | 143 | 126 | 0 | 418 | 0 |

Two steps, each tested at 0.025:

| Card | From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Seen |
|---|---|---|---|---|---|---|---|---|---|---|
| A40 | 7B | 14B | 388 | 393 | 21 | 26 | 1.1 | -2.3 to 4.5 | 0.560 | no |
| A40 | 14B | 32B | 393 | 418 | 7 | 32 | 5.6 | 2.5 to 8.6 | 0.000 | yes |
| A100 | 7B | 14B | 388 | 393 | 21 | 26 | 1.1 | -2.3 to 4.5 | 0.560 | no |
| A100 | 14B | 32B | 393 | 418 | 7 | 32 | 5.6 | 2.5 to 8.6 | 0.000 | yes |

The step from 14B to 32B is seen on both cards, with the same counts: 32 questions gained and
7 lost, all 7 lost ones in the hard third. The counts are the same because 14B and 32B gave the same
450 letters on both cards; the 7B model differs between the cards in 2 letters, none of them
between right and wrong.

## Against what was expected

Every range of the plans, and what was measured. Speeds are multiples of the 7B model of the job.

| Part | Card | Model | What | Expected | Measured | |
|---|---|---|---|---|---|---|
| A | A40 | 0.5B | weights in memory, GiB | 0.9 to 1.1 | 0.93 | as expected |
| A | A40 | 0.5B | right answers | 170 to 260 | 188 | as expected |
| A | A40 | 0.5B | room for conversations, tokens | 3,150,000 to 3,400,000 | 3,305,472 | as expected |
| A | A40 | 0.5B | speed against 7B, short / 1 | 5 to 9.5 | 9.8 | **not as expected** |
| A | A40 | 0.5B | speed against 7B, short / 64 | 4 to 11 | 7.97 | as expected |
| A | A40 | 0.5B | speed against 7B, long / 16 | 5 to 14 | 8.56 | as expected |
| A | A40 | 1.5B | weights in memory, GiB | 2.85 to 3.1 | 2.98 | as expected |
| A | A40 | 1.5B | right answers | 275 to 335 | 340 | **not as expected** |
| A | A40 | 1.5B | room for conversations, tokens | 1,280,000 to 1,370,000 | 1,339,392 | as expected |
| A | A40 | 1.5B | speed against 7B, short / 1 | 3 to 4.6 | 3.87 | as expected |
| A | A40 | 1.5B | speed against 7B, short / 64 | 2.8 to 4.9 | 3.58 | as expected |
| A | A40 | 1.5B | speed against 7B, long / 16 | 3 to 5.2 | 3.49 | as expected |
| A | A40 | 7B | right answers | 384 to 390 | 387 | as expected |
| A | A40 | 14B | weights in memory, GiB | 27.4 to 27.9 | 27.57 | as expected |
| A | A40 | 14B | right answers | 390 to 415 | 400 | as expected |
| A | A40 | 14B | room for conversations, tokens | 51,000 to 61,000 | 54,272 | as expected |
| A | A40 | 14B | speed against 7B, short / 1 | 0.45 to 0.6 | 0.55 | as expected |
| A | A40 | 14B | speed against 7B, short / 64 | 0.42 to 0.6 | 0.48 | as expected |
| A | A40 | 14B | speed against 7B, long / 16 | 0.3 to 0.55 | 0.43 | as expected |
| A | A100 | 0.5B | weights in memory, GiB | 0.9 to 1.1 | 0.93 | as expected |
| A | A100 | 0.5B | right answers | 170 to 260 | 187 | as expected |
| A | A100 | 0.5B | room for conversations, tokens | 2,780,000 to 3,000,000 | 2,916,352 | as expected |
| A | A100 | 0.5B | speed against 7B, short / 1 | 2.5 to 5.5 | 5.54 | **not as expected** |
| A | A100 | 0.5B | speed against 7B, short / 64 | 2.5 to 6 | 5.75 | as expected |
| A | A100 | 0.5B | speed against 7B, long / 16 | 4 to 13 | 7.36 | as expected |
| A | A100 | 1.5B | weights in memory, GiB | 2.85 to 3.1 | 2.98 | as expected |
| A | A100 | 1.5B | right answers | 275 to 335 | 341 | **not as expected** |
| A | A100 | 1.5B | room for conversations, tokens | 1,120,000 to 1,200,000 | 1,171,456 | as expected |
| A | A100 | 1.5B | speed against 7B, short / 1 | 2 to 3.4 | 2.64 | as expected |
| A | A100 | 1.5B | speed against 7B, short / 64 | 2.2 to 4.6 | 3.17 | as expected |
| A | A100 | 1.5B | speed against 7B, long / 16 | 2.8 to 5.2 | 3.35 | as expected |
| A | A100 | 7B | right answers | 384 to 390 | 388 | as expected |
| A | A100 | 14B | weights in memory, GiB | 27.4 to 27.9 | 27.57 | as expected |
| A | A100 | 14B | right answers | 390 to 415 | 400 | as expected |
| A | A100 | 14B | room for conversations, tokens | 27,000 to 36,000 | 30,208 | as expected |
| A | A100 | 14B | speed against 7B, short / 1 | 0.45 to 0.6 | 0.52 | as expected |
| A | A100 | 14B | speed against 7B, short / 64 | 0.42 to 0.6 | 0.52 | as expected |
| A | A100 | 14B | speed against 7B, long / 16 | 0.25 to 0.55 | 0.34 | as expected |
| B | H200 | 7B | right answers | 384 to 390 | 387 | as expected |
| B | H200 | 14B | weights in memory, GiB | 27.4 to 27.9 | 27.57 | as expected |
| B | H200 | 14B | right answers | 390 to 415 | 399 | as expected |
| B | H200 | 14B | room for conversations, tokens | 500,000 to 530,000 | 515,584 | as expected |
| B | H200 | 14B | speed against 7B, short / 1 | 0.45 to 0.62 | 0.54 | as expected |
| B | H200 | 14B | speed against 7B, short / 64 | 0.42 to 0.62 | 0.5 | as expected |
| B | H200 | 14B | speed against 7B, long / 16 | 0.42 to 0.62 | 0.48 | as expected |
| B | H200 | 32B | weights in memory, GiB | 60.9 to 61.5 | 61.04 | as expected |
| B | H200 | 32B | right answers | 398 to 425 | 414 | as expected |
| B | H200 | 32B | room for conversations, tokens | 238,000 to 258,000 | 248,832 | as expected |
| B | H200 | 32B | speed against 7B, short / 1 | 0.2 to 0.32 | 0.26 | as expected |
| B | H200 | 32B | speed against 7B, short / 64 | 0.18 to 0.3 | 0.24 | as expected |
| B | H200 | 32B | speed against 7B, long / 16 | 0.18 to 0.3 | 0.23 | as expected |
| C | A40 | 7B | right answers | 385 to 392 | 388 | as expected |
| C | A40 | 14B | weights in memory, GiB | 9.2 to 9.6 | 9.38 | as expected |
| C | A40 | 14B | right answers | 388 to 415 | 393 | as expected |
| C | A40 | 14B | room for conversations, tokens | 149,000 to 161,000 | 153,600 | as expected |
| C | A40 | 14B | speed against 7B, short / 1 | 0.45 to 0.65 | 0.55 | as expected |
| C | A40 | 14B | speed against 7B, short / 64 | 0.4 to 0.62 | 0.48 | as expected |
| C | A40 | 14B | speed against 7B, long / 16 | 0.4 to 0.62 | 0.47 | as expected |
| C | A40 | 32B | weights in memory, GiB | 17.9 to 18.4 | 18.14 | as expected |
| C | A40 | 32B | right answers | 396 to 425 | 418 | as expected |
| C | A40 | 32B | room for conversations, tokens | 76,000 to 85,000 | 80,896 | as expected |
| C | A40 | 32B | speed against 7B, short / 1 | 0.22 to 0.36 | 0.27 | as expected |
| C | A40 | 32B | speed against 7B, short / 64 | 0.17 to 0.3 | 0.23 | as expected |
| C | A40 | 32B | speed against 7B, long / 16 | 0.12 to 0.3 | 0.22 | as expected |
| C | A100 | 7B | right answers | 385 to 392 | 388 | as expected |
| C | A100 | 14B | weights in memory, GiB | 9.2 to 9.6 | 9.38 | as expected |
| C | A100 | 14B | right answers | 388 to 415 | 393 | as expected |
| C | A100 | 14B | room for conversations, tokens | 125,000 to 137,000 | 129,024 | as expected |
| C | A100 | 14B | speed against 7B, short / 1 | 0.45 to 0.65 | 0.57 | as expected |
| C | A100 | 14B | speed against 7B, short / 64 | 0.4 to 0.62 | 0.51 | as expected |
| C | A100 | 14B | speed against 7B, long / 16 | 0.4 to 0.62 | 0.48 | as expected |
| C | A100 | 32B | weights in memory, GiB | 17.9 to 18.4 | 18.14 | as expected |
| C | A100 | 32B | right answers | 396 to 425 | 418 | as expected |
| C | A100 | 32B | room for conversations, tokens | 58,000 to 67,000 | 62,464 | as expected |
| C | A100 | 32B | speed against 7B, short / 1 | 0.22 to 0.36 | 0.31 | as expected |
| C | A100 | 32B | speed against 7B, short / 64 | 0.17 to 0.3 | 0.25 | as expected |
| C | A100 | 32B | speed against 7B, long / 16 | 0.12 to 0.3 | 0.22 | as expected |

## Across parts A and C: the same card, 16 bits against 4 bits

**Not a comparison the plan made, and not within one job:** the two parts ran as separate jobs on
the same kind of card, a few hours to a day apart. The 7B models of both jobs repeat the earlier
runs (see "Checked first"), which is the reason to set them side by side at all. Speeds are the
4-bit model's as a multiple of the 16-bit model's.

| Card | 16 bit | 4 bit | Right, 16 bit | Right, 4 bit | Lost | Gained | p | short / 1 | short / 64 | long / 16 | Room, 16 bit | Room, 4 bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A40 | 7B | 7B | 387 | 388 | 9 | 10 | 1.000 | 3.00 | 1.45 | 1.06 | 447,488 | 615,424 |
| A40 | 14B | 14B | 400 | 393 | 10 | 3 | 0.092 | 2.98 | 1.44 | 1.16 | 54,272 | 153,600 |
| A40 | 14B | 32B | 400 | 418 | 10 | 28 | 0.005 | 1.49 | 0.69 | 0.55 | 54,272 | 80,896 |
| A40 | 7B | 32B | 387 | 418 | 7 | 38 | 0.000 | 0.82 | 0.33 | 0.24 | 447,488 | 80,896 |
| A100 | 7B | 7B | 388 | 388 | 9 | 9 | 1.000 | 2.23 | 1.18 | 0.95 | 364,544 | 531,456 |
| A100 | 14B | 14B | 400 | 393 | 10 | 3 | 0.092 | 2.46 | 1.16 | 1.33 | 30,208 | 129,024 |
| A100 | 14B | 32B | 400 | 418 | 10 | 28 | 0.005 | 1.33 | 0.56 | 0.60 | 30,208 | 62,464 |
| A100 | 7B | 32B | 388 | 418 | 7 | 37 | 0.000 | 0.69 | 0.29 | 0.21 | 364,544 | 62,464 |

- **14B at 16 bits against 32B at 4 bits** is the choice a 40 or 48 GB card offers. The 32B model
  in 4 bits answered 418 questions right where 14B in 16 bits answered 400 (28 gained, 10 lost,
  p = 0.005, the same on both cards), left more room for conversations, and with one request at a time
  wrote 1.49 (A40) and 1.33 (A100) times as fast. With 64 requests at once it wrote at 0.69 and 0.56
  of the 14B speed.
- **14B in 4 bits against 14B in 16 bits:** 393 right against 400 (10 lost, 3 gained, p = 0.092): no loss
  that 450 questions show at the level used here, but more lost than gained, unlike the 7B model
  in the compression runs.

## Across parts B and C: the 32B model at 16 bits and at 4 bits

**Not a comparison the plan made, not within one job and not on one card:** 32B at 16 bits ran
on the H200, 32B at 4 bits on the A40 and the A100, one to two days earlier. Only the answers
can be set side by side; speed and room belong to the card.

| 4 bit, on | Right, 4 bit | Right, 16 bit on the H200 | Right only at 4 bits | Right only at 16 bits | p | Letters that differ |
|---|---|---|---|---|---|---|
| A40 | 418 | 414 | 6 | 2 | 0.289 | 10 |
| A100 | 418 | 414 | 6 | 2 | 0.289 | 10 |

At 16 bits the 32B model answered 414 of the 450 questions right, at 4 bits 418: 6 questions were
right only at 4 bits and 2 only at 16 bits. That is no difference that 450 questions show, in
either direction. Part of it can come from the card and not from the weights: the same model
with the same weights also changes a few letters from one card to another.

| Model | Against | Letters that differ | Of them between right and wrong | Right on the H200 | Right on the other card |
|---|---|---|---|---|---|
| 7B | A40 | 4 | 2 | 387 | 387 |
| 7B | A100 | 3 | 1 | 387 | 388 |
| 14B | A40 | 2 | 1 | 399 | 400 |
| 14B | A100 | 2 | 1 | 399 | 400 |

## Not shown by these records

- Why the 7B model is slower on the H200 than in the published run (see "Checked first", 1).
- Speed and room of 16 bits against 4 bits for the 32B model on one card: the 16-bit weights fit
  only on the H200, and the 4-bit weights were not run there.
- One run per card and part. The repeats within a job lie close together; a second job was not
  run.
- 450 questions do not separate 7B from 14B. A gain of up to 6.4 points at 16 bits is not
  excluded, and neither is none.
- How much the 0.5B model knows. A quarter of its replies were not a letter; with a longer reply
  allowed, or a different way of asking, its number would be different.
- One family of models, one way of compressing (the maker's GPTQ weights), one serving program.
- Speed is throughput at a fixed number of requests at once, not waiting time under arriving
  traffic. For 14B at 16 bits and 32B at 4 bits the cell with 16 long prompts at once measures a
  full card (see "Checked first", 5).

## Cost

| Part | Card | Job ran | Charged | Expected | Limit |
|---|---|---|---|---|---|
| A | A40 | 34 min 19 s | 0.29 SU | 0.4 SU | 1 SU |
| A | A100 | 19 min 58 s | 0.33 SU | 0.5 SU | 1.25 SU |
| B | H200, interactive partition | 13 min 46 s | 1.38 SU | 3.5 SU | 6 SU |
| C | A40 | 42 min 17 s | 0.35 SU | 0.5 SU | 1 SU |
| C | A100 | 24 min 19 s | 0.41 SU | 0.5 SU | 1.25 SU |
| **All three parts** | | | **2.75 SU** | **5.4 SU** | **10.5 SU** |

Expected and limit of part B are those of the interactive partition, where a GPU hour costs
6 SU. The job was first submitted to `gpuH200x8` (3 SU), waited there two days without starting
and was cancelled at no charge.

**The H200 job took 13 min 46 s where 35 minutes were expected, and nothing was left out:** every
model has its 7 cells with 3 repeats, 864 speed requests and 900 questions. The three stages took
131 / 225 / 428 s for 7B / 14B / 32B. Of that the servers needed 44 / 58 / 82 s to start; reading the weights
took 9.9 / 23.6 / 43.1 s. The estimate was scaled from the 7B stage of the published H200 run, which
took 428 s: it had 14 cells where a stage here has 7, and its server needed 212 s to start. On top
came an allowance for reading larger weight files from shared storage, which was not needed.

## Files

`<part>/<card>/<model>__vllm/` holds `cells.jsonl`, `repeats.jsonl`, `requests.jsonl`,
`samples.jsonl`, `quality.jsonl` and `quality_pass2.jsonl` (the two rounds of questions),
`stage.json` and the server's log. In the logs the project directory is written `<root>`, the
home directory `<home>` and the temporary directory `<tmp>`. The reports here were made with the
program of this repository, which also counts the replies that were not a letter; every other figure
is that of the reports the jobs wrote.
