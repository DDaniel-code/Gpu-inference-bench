Card: a40. Plan: size. Speeds are ratios to qwen2.5-7b, measured in the same run.

| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 0.49 | 16 | ok | 0.93 | 0.52 | compiled in this run | 3,305,472 | 37.83 | 516 |
| qwen2.5-1.5b | 1.54 | 16 | ok | 2.98 | 0.52 | compiled in this run | 1,339,392 | 35.77 | 209 |
| qwen2.5-7b | 7.62 | 16 | ok | 14.29 | 1.04 | compiled in this run | 447,488 | 23.9 | 69 |
| qwen2.5-14b | 14.77 | 16 | ok | 27.57 | 1.49 | compiled in this run | 54,272 | 9.94 | 8 |

**qwen2.5-14b: the room holds 8 long conversations at once, not the 16 that the long/16 cell sends. The others wait their turn, so that cell measures a full card and not 16 at once.**

| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |
|---|---|---|---|---|---|---|
| qwen2.5-0.5b | short/1 | 347.3 | 347.2 to 347.4 | 9.80 | faster | 97.7 |
| qwen2.5-0.5b | short/4 | 1,213.9 | 1,213.1 to 1,214.5 | 8.99 | faster | 99.1 |
| qwen2.5-0.5b | short/16 | 4,264.5 | 4,252.8 to 4,274.9 | 9.03 | faster | 93.7 |
| qwen2.5-0.5b | short/32 | 6,904.1 | 6,899.3 to 6,907.9 | 8.09 | faster | 91.2 |
| qwen2.5-0.5b | short/64 | 10,541.9 | 10,534.9 to 10,546.0 | 7.97 | faster | 94.9 |
| qwen2.5-0.5b | long/1 | 269.3 | 269.2 to 269.5 | 9.64 | faster | 96.7 |
| qwen2.5-0.5b | long/16 | 887.9 | 885.8 to 889.5 | 8.56 | faster | 99.1 |
| qwen2.5-1.5b | short/1 | 137.3 | 137.3 to 137.3 | 3.87 | faster | 99.2 |
| qwen2.5-1.5b | short/4 | 541.4 | 541.3 to 541.5 | 4.01 | faster | 99.7 |
| qwen2.5-1.5b | short/16 | 1,866.9 | 1,865.9 to 1,868.5 | 3.95 | faster | 100.0 |
| qwen2.5-1.5b | short/32 | 3,017.9 | 3,017.2 to 3,018.9 | 3.54 | faster | 98.4 |
| qwen2.5-1.5b | short/64 | 4,740.8 | 4,673.9 to 4,775.3 | 3.58 | faster | 95.4 |
| qwen2.5-1.5b | long/1 | 105.1 | 105.1 to 105.1 | 3.76 | faster | 98.6 |
| qwen2.5-1.5b | long/16 | 362.4 | 362.0 to 362.9 | 3.49 | faster | 99.1 |
| qwen2.5-7b | short/1 | 35.5 | 35.4 to 35.5 |  | baseline | 99.6 |
| qwen2.5-7b | short/4 | 135.1 | 135.1 to 135.1 |  | baseline | 100.0 |
| qwen2.5-7b | short/16 | 472.3 | 472.2 to 472.5 |  | baseline | 99.6 |
| qwen2.5-7b | short/32 | 853.8 | 853.1 to 854.5 |  | baseline | 99.5 |
| qwen2.5-7b | short/64 | 1,322.6 | 1,321.8 to 1,323.4 |  | baseline | 100.0 |
| qwen2.5-7b | long/1 | 27.9 | 27.9 to 28.0 |  | baseline | 99.8 |
| qwen2.5-7b | long/16 | 103.8 | 103.7 to 103.9 |  | baseline | 99.9 |
| qwen2.5-14b | short/1 | 19.5 | 19.5 to 19.5 | 0.55 | slower | 99.9 |
| qwen2.5-14b | short/4 | 72.1 | 72.1 to 72.1 | 0.53 | slower | 99.9 |
| qwen2.5-14b | short/16 | 250.3 | 250.2 to 250.3 | 0.53 | slower | 99.8 |
| qwen2.5-14b | short/32 | 423.2 | 422.9 to 423.5 | 0.50 | slower | 100.0 |
| qwen2.5-14b | short/64 | 639.4 | 638.8 to 640.2 | 0.48 | slower | 99.5 |
| qwen2.5-14b | long/1 | 14.9 | 14.9 to 14.9 | 0.53 | slower | 99.9 |
| qwen2.5-14b | long/16 | 44.4 | 44.3 to 44.5 | 0.43 | slower | 99.9 |


| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |
|---|---|---|---|---|---|
| qwen2.5-0.5b | 188 | 450 | 116 | 191 | 14 |
| qwen2.5-1.5b | 340 | 450 | 0 | 337 | 5 |
| qwen2.5-7b | 387 | 450 | 0 | 387 | 0 |
| qwen2.5-14b | 400 | 450 | 0 | 400 | 0 |

**qwen2.5-0.5b: 116 of 450 replies were not a letter and count as wrong. Its number of right answers also measures whether it answers in the form that was asked for: of the 334 replies that were a letter, 188 were right.**

| From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Gain that would most likely show, points |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | qwen2.5-1.5b | 188 | 340 | 16 | 168 | 33.8 | 27.5 to 39.8 | 0.000 | 5.6 |
| qwen2.5-1.5b | qwen2.5-7b | 340 | 387 | 11 | 58 | 10.4 | 6.1 to 14.7 | 0.000 | 4.8 |
| qwen2.5-7b | qwen2.5-14b | 387 | 400 | 15 | 28 | 2.9 | -0.6 to 6.4 | 0.066 | 5.4 |

qwen2.5-0.5b to qwen2.5-1.5b: a gain of right answers was seen.
qwen2.5-1.5b to qwen2.5-7b: a gain of right answers was seen.
qwen2.5-7b to qwen2.5-14b: no difference in right answers was seen; a gain of up to 6.4 points is not excluded.
qwen2.5-0.5b: expected weights_gib 0.9 to 1.1, measured 0.93.
qwen2.5-0.5b: expected right answers 170 to 260, measured 188.
qwen2.5-0.5b: expected cache_tokens 3150000 to 3400000, measured 3305472.
qwen2.5-0.5b: expected speed short/1 5.0 to 9.5, measured 9.796: not as expected.
qwen2.5-0.5b: expected speed short/64 4.0 to 11.0, measured 7.971.
qwen2.5-0.5b: expected speed long/16 5.0 to 14.0, measured 8.556.
qwen2.5-1.5b: expected weights_gib 2.85 to 3.1, measured 2.98.
qwen2.5-1.5b: expected right answers 275 to 335, measured 340: not as expected.
qwen2.5-1.5b: expected cache_tokens 1280000 to 1370000, measured 1339392.
qwen2.5-1.5b: expected speed short/1 3.0 to 4.6, measured 3.872.
qwen2.5-1.5b: expected speed short/64 2.8 to 4.9, measured 3.584.
qwen2.5-1.5b: expected speed long/16 3.0 to 5.2, measured 3.492.
qwen2.5-7b: expected right answers 384 to 390, measured 387.
qwen2.5-14b: expected weights_gib 27.4 to 27.9, measured 27.57.
qwen2.5-14b: expected right answers 390 to 415, measured 400.
qwen2.5-14b: expected cache_tokens 51000 to 61000, measured 54272.
qwen2.5-14b: expected speed short/1 0.45 to 0.6, measured 0.55.
qwen2.5-14b: expected speed short/64 0.42 to 0.6, measured 0.483.
qwen2.5-14b: expected speed long/16 0.3 to 0.55, measured 0.428.
