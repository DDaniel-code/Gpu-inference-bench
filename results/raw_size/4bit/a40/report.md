Card: a40. Plan: size_4bit. Speeds are ratios to qwen2.5-7b-gptq-int4, measured in the same run.

| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | 7.62 | 4 | ok | 5.29 | 1.03 | compiled in this run | 615,424 | 32.87 | 96 |
| qwen2.5-14b-gptq-int4 | 14.77 | 4 | ok | 9.38 | 1.48 | compiled in this run | 153,600 | 28.12 | 24 |
| qwen2.5-32b-gptq-int4 | 32.76 | 4 | ok | 18.14 | 0.54 | compiled in this run | 80,896 | 19.75 | 12 |

**qwen2.5-32b-gptq-int4: the room holds 12 long conversations at once, not the 16 that the long/16 cell sends. The others wait their turn, so that cell measures a full card and not 16 at once.**

| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |
|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | short/1 | 106.5 | 106.5 to 106.6 |  | baseline | 99.3 |
| qwen2.5-7b-gptq-int4 | short/4 | 389.1 | 389.1 to 389.2 |  | baseline | 99.5 |
| qwen2.5-7b-gptq-int4 | short/16 | 1,107.5 | 1,107.2 to 1,107.7 |  | baseline | 100.0 |
| qwen2.5-7b-gptq-int4 | short/32 | 1,574.8 | 1,572.1 to 1,576.5 |  | baseline | 99.8 |
| qwen2.5-7b-gptq-int4 | short/64 | 1,913.8 | 1,911.7 to 1,916.6 |  | baseline | 99.9 |
| qwen2.5-7b-gptq-int4 | long/1 | 58.1 | 58.0 to 58.1 |  | baseline | 98.9 |
| qwen2.5-7b-gptq-int4 | long/16 | 110.2 | 110.0 to 110.3 |  | baseline | 100.0 |
| qwen2.5-14b-gptq-int4 | short/1 | 58.2 | 58.2 to 58.2 | 0.55 | slower | 100.0 |
| qwen2.5-14b-gptq-int4 | short/4 | 205.0 | 204.3 to 205.4 | 0.53 | slower | 99.9 |
| qwen2.5-14b-gptq-int4 | short/16 | 558.8 | 558.4 to 559.3 | 0.51 | slower | 100.0 |
| qwen2.5-14b-gptq-int4 | short/32 | 789.8 | 789.0 to 790.3 | 0.50 | slower | 99.7 |
| qwen2.5-14b-gptq-int4 | short/64 | 920.6 | 918.6 to 922.5 | 0.48 | slower | 99.8 |
| qwen2.5-14b-gptq-int4 | long/1 | 29.2 | 29.2 to 29.3 | 0.50 | slower | 99.5 |
| qwen2.5-14b-gptq-int4 | long/16 | 51.5 | 51.1 to 51.8 | 0.47 | slower | 100.0 |
| qwen2.5-32b-gptq-int4 | short/1 | 29.0 | 29.0 to 29.1 | 0.27 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | short/4 | 101.3 | 101.2 to 101.3 | 0.26 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | short/16 | 272.0 | 271.6 to 272.5 | 0.25 | slower | 100.0 |
| qwen2.5-32b-gptq-int4 | short/32 | 384.2 | 384.0 to 384.4 | 0.24 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | short/64 | 440.2 | 437.8 to 442.9 | 0.23 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | long/1 | 14.3 | 14.3 to 14.3 | 0.25 | slower | 100.0 |
| qwen2.5-32b-gptq-int4 | long/16 | 24.6 | 24.6 to 24.6 | 0.22 | slower | 100.0 |


| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |
|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | 388 | 450 | 0 | 388 | 0 |
| qwen2.5-14b-gptq-int4 | 393 | 450 | 0 | 392 | 1 |
| qwen2.5-32b-gptq-int4 | 418 | 450 | 0 | 418 | 0 |


| From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Gain that would most likely show, points |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | qwen2.5-14b-gptq-int4 | 388 | 393 | 21 | 26 | 1.1 | -2.3 to 4.5 | 0.560 | 5.8 |
| qwen2.5-14b-gptq-int4 | qwen2.5-32b-gptq-int4 | 393 | 418 | 7 | 32 | 5.6 | 2.5 to 8.6 | 0.000 | 3.9 |

qwen2.5-7b-gptq-int4 to qwen2.5-14b-gptq-int4: no difference in right answers was seen; a gain of up to 4.5 points is not excluded.
qwen2.5-14b-gptq-int4 to qwen2.5-32b-gptq-int4: a gain of right answers was seen.
qwen2.5-7b-gptq-int4: expected right answers 385 to 392, measured 388.
qwen2.5-14b-gptq-int4: expected weights_gib 9.2 to 9.6, measured 9.38.
qwen2.5-14b-gptq-int4: expected right answers 388 to 415, measured 393.
qwen2.5-14b-gptq-int4: expected cache_tokens 149000 to 161000, measured 153600.
qwen2.5-14b-gptq-int4: expected speed short/1 0.45 to 0.65, measured 0.546.
qwen2.5-14b-gptq-int4: expected speed short/64 0.4 to 0.62, measured 0.481.
qwen2.5-14b-gptq-int4: expected speed long/16 0.4 to 0.62, measured 0.467.
qwen2.5-32b-gptq-int4: expected weights_gib 17.9 to 18.4, measured 18.14.
qwen2.5-32b-gptq-int4: expected right answers 396 to 425, measured 418.
qwen2.5-32b-gptq-int4: expected cache_tokens 76000 to 85000, measured 80896.
qwen2.5-32b-gptq-int4: expected speed short/1 0.22 to 0.36, measured 0.273.
qwen2.5-32b-gptq-int4: expected speed short/64 0.17 to 0.3, measured 0.23.
qwen2.5-32b-gptq-int4: expected speed long/16 0.12 to 0.3, measured 0.223.
