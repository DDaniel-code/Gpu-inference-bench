Card: a100. Plan: size_4bit. Speeds are ratios to qwen2.5-7b-gptq-int4, measured in the same run.

| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | 7.62 | 4 | ok | 5.29 | 1.03 | compiled in this run | 531,456 | 28.38 | 83 |
| qwen2.5-14b-gptq-int4 | 14.77 | 4 | ok | 9.38 | 1.48 | compiled in this run | 129,024 | 23.62 | 20 |
| qwen2.5-32b-gptq-int4 | 32.76 | 4 | ok | 18.14 | 0.54 | compiled in this run | 62,464 | 15.25 | 9 |

**qwen2.5-32b-gptq-int4: the room holds 9 long conversations at once, not the 16 that the long/16 cell sends. The others wait their turn, so that cell measures a full card and not 16 at once.**

| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |
|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | short/1 | 179.9 | 179.8 to 179.9 |  | baseline | 98.2 |
| qwen2.5-7b-gptq-int4 | short/4 | 651.1 | 651.0 to 651.3 |  | baseline | 99.1 |
| qwen2.5-7b-gptq-int4 | short/16 | 1,904.4 | 1,903.8 to 1,905.6 |  | baseline | 98.3 |
| qwen2.5-7b-gptq-int4 | short/32 | 2,774.1 | 2,772.9 to 2,776.2 |  | baseline | 100.0 |
| qwen2.5-7b-gptq-int4 | short/64 | 3,269.6 | 3,268.6 to 3,270.4 |  | baseline | 100.0 |
| qwen2.5-7b-gptq-int4 | long/1 | 102.4 | 102.3 to 102.4 |  | baseline | 98.7 |
| qwen2.5-7b-gptq-int4 | long/16 | 211.2 | 211.1 to 211.2 |  | baseline | 100.0 |
| qwen2.5-14b-gptq-int4 | short/1 | 103.2 | 103.2 to 103.2 | 0.57 | slower | 99.3 |
| qwen2.5-14b-gptq-int4 | short/4 | 370.6 | 370.4 to 370.8 | 0.57 | slower | 99.6 |
| qwen2.5-14b-gptq-int4 | short/16 | 1,022.9 | 1,022.1 to 1,023.6 | 0.54 | slower | 100.0 |
| qwen2.5-14b-gptq-int4 | short/32 | 1,451.2 | 1,450.8 to 1,452.1 | 0.52 | slower | 99.1 |
| qwen2.5-14b-gptq-int4 | short/64 | 1,680.7 | 1,680.2 to 1,681.0 | 0.51 | slower | 99.2 |
| qwen2.5-14b-gptq-int4 | long/1 | 54.8 | 54.8 to 54.8 | 0.54 | slower | 99.3 |
| qwen2.5-14b-gptq-int4 | long/16 | 101.4 | 101.4 to 101.5 | 0.48 | slower | 99.9 |
| qwen2.5-32b-gptq-int4 | short/1 | 55.8 | 55.8 to 55.8 | 0.31 | slower | 99.6 |
| qwen2.5-32b-gptq-int4 | short/4 | 196.2 | 196.2 to 196.2 | 0.30 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | short/16 | 520.8 | 520.8 to 520.9 | 0.27 | slower | 99.8 |
| qwen2.5-32b-gptq-int4 | short/32 | 715.0 | 714.9 to 715.0 | 0.26 | slower | 100.0 |
| qwen2.5-32b-gptq-int4 | short/64 | 811.4 | 809.6 to 812.4 | 0.25 | slower | 99.6 |
| qwen2.5-32b-gptq-int4 | long/1 | 27.7 | 27.7 to 27.7 | 0.27 | slower | 99.7 |
| qwen2.5-32b-gptq-int4 | long/16 | 46.1 | 46.0 to 46.1 | 0.22 | slower | 100.0 |


| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |
|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int4 | 388 | 450 | 0 | 388 | 0 |
| qwen2.5-14b-gptq-int4 | 393 | 450 | 0 | 394 | 1 |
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
qwen2.5-14b-gptq-int4: expected cache_tokens 125000 to 137000, measured 129024.
qwen2.5-14b-gptq-int4: expected speed short/1 0.45 to 0.65, measured 0.574.
qwen2.5-14b-gptq-int4: expected speed short/64 0.4 to 0.62, measured 0.514.
qwen2.5-14b-gptq-int4: expected speed long/16 0.4 to 0.62, measured 0.48.
qwen2.5-32b-gptq-int4: expected weights_gib 17.9 to 18.4, measured 18.14.
qwen2.5-32b-gptq-int4: expected right answers 396 to 425, measured 418.
qwen2.5-32b-gptq-int4: expected cache_tokens 58000 to 67000, measured 62464.
qwen2.5-32b-gptq-int4: expected speed short/1 0.22 to 0.36, measured 0.31.
qwen2.5-32b-gptq-int4: expected speed short/64 0.17 to 0.3, measured 0.248.
qwen2.5-32b-gptq-int4: expected speed long/16 0.12 to 0.3, measured 0.218.
