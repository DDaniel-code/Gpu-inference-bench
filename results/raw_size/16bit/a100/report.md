Card: a100. Plan: size. Speeds are ratios to qwen2.5-7b, measured in the same run.

| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 0.49 | 16 | ok | 0.93 | 0.52 | compiled in this run | 2,916,352 | 33.38 | 455 |
| qwen2.5-1.5b | 1.54 | 16 | ok | 2.98 | 0.52 | compiled in this run | 1,171,456 | 31.28 | 183 |
| qwen2.5-7b | 7.62 | 16 | ok | 14.29 | 1.04 | compiled in this run | 364,544 | 19.47 | 56 |
| qwen2.5-14b | 14.77 | 16 | ok | 27.57 | 1.49 | compiled in this run | 30,208 | 5.53 | 4 |

**qwen2.5-14b: the room holds 4 long conversations at once, not the 16 that the long/16 cell sends. The others wait their turn, so that cell measures a full card and not 16 at once.**

| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |
|---|---|---|---|---|---|---|
| qwen2.5-0.5b | short/1 | 446.5 | 446.2 to 446.9 | 5.54 | faster | 96.9 |
| qwen2.5-0.5b | short/4 | 1,605.9 | 1,602.9 to 1,609.7 | 5.04 | faster | 96.8 |
| qwen2.5-0.5b | short/16 | 5,835.2 | 5,829.4 to 5,838.5 | 5.36 | faster | 97.3 |
| qwen2.5-0.5b | short/32 | 10,143.8 | 10,132.7 to 10,158.4 | 5.54 | faster | 66.7 |
| qwen2.5-0.5b | short/64 | 15,987.7 | 15,980.1 to 15,998.5 | 5.75 | faster | 84.2 |
| qwen2.5-0.5b | long/1 | 370.9 | 370.4 to 371.2 | 5.95 | faster | 93.5 |
| qwen2.5-0.5b | long/16 | 1,632.4 | 1,631.5 to 1,633.4 | 7.36 | faster | 99.0 |
| qwen2.5-1.5b | short/1 | 212.8 | 212.7 to 212.8 | 2.64 | faster | 97.9 |
| qwen2.5-1.5b | short/4 | 904.8 | 904.5 to 905.4 | 2.84 | faster | 98.8 |
| qwen2.5-1.5b | short/16 | 3,282.8 | 3,277.1 to 3,287.8 | 3.01 | faster | 96.0 |
| qwen2.5-1.5b | short/32 | 5,493.2 | 5,333.6 to 5,575.0 | 3.00 | faster | 92.8 |
| qwen2.5-1.5b | short/64 | 8,804.9 | 8,801.7 to 8,809.2 | 3.17 | faster | 100.0 |
| qwen2.5-1.5b | long/1 | 172.0 | 171.9 to 172.0 | 2.76 | faster | 97.7 |
| qwen2.5-1.5b | long/16 | 744.2 | 743.9 to 744.4 | 3.35 | faster | 99.1 |
| qwen2.5-7b | short/1 | 80.6 | 80.6 to 80.6 |  | baseline | 99.5 |
| qwen2.5-7b | short/4 | 318.5 | 318.4 to 318.5 |  | baseline | 99.6 |
| qwen2.5-7b | short/16 | 1,089.1 | 1,088.7 to 1,089.3 |  | baseline | 99.0 |
| qwen2.5-7b | short/32 | 1,832.8 | 1,830.5 to 1,837.4 |  | baseline | 98.3 |
| qwen2.5-7b | short/64 | 2,778.4 | 2,777.4 to 2,779.9 |  | baseline | 97.9 |
| qwen2.5-7b | long/1 | 62.3 | 62.3 to 62.3 |  | baseline | 98.9 |
| qwen2.5-7b | long/16 | 221.9 | 221.9 to 221.9 |  | baseline | 99.7 |
| qwen2.5-14b | short/1 | 42.0 | 42.0 to 42.0 | 0.52 | slower | 99.4 |
| qwen2.5-14b | short/4 | 163.4 | 163.4 to 163.4 | 0.51 | slower | 99.9 |
| qwen2.5-14b | short/16 | 553.1 | 553.0 to 553.2 | 0.51 | slower | 99.4 |
| qwen2.5-14b | short/32 | 930.2 | 930.0 to 930.3 | 0.51 | slower | 99.9 |
| qwen2.5-14b | short/64 | 1,446.0 | 1,445.8 to 1,446.1 | 0.52 | slower | 99.7 |
| qwen2.5-14b | long/1 | 32.2 | 32.2 to 32.2 | 0.52 | slower | 99.6 |
| qwen2.5-14b | long/16 | 76.5 | 76.5 to 76.5 | 0.34 | slower | 100.0 |

qwen2.5-0.5b: in short/32, short/64 the card was busy less than 90 % of the time. There the speed is held back by something in front of the card, and the ratio says less about the model's size.

| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |
|---|---|---|---|---|---|
| qwen2.5-0.5b | 187 | 450 | 115 | 186 | 9 |
| qwen2.5-1.5b | 341 | 450 | 0 | 338 | 4 |
| qwen2.5-7b | 388 | 450 | 0 | 387 | 1 |
| qwen2.5-14b | 400 | 450 | 0 | 400 | 0 |

**qwen2.5-0.5b: 115 of 450 replies were not a letter and count as wrong. Its number of right answers also measures whether it answers in the form that was asked for: of the 335 replies that were a letter, 187 were right.**

| From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Gain that would most likely show, points |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | qwen2.5-1.5b | 187 | 341 | 15 | 169 | 34.2 | 28.0 to 40.2 | 0.000 | 5.4 |
| qwen2.5-1.5b | qwen2.5-7b | 341 | 388 | 13 | 60 | 10.4 | 6.0 to 14.8 | 0.000 | 5.1 |
| qwen2.5-7b | qwen2.5-14b | 388 | 400 | 16 | 28 | 2.7 | -0.9 to 6.2 | 0.096 | 5.6 |

qwen2.5-0.5b to qwen2.5-1.5b: a gain of right answers was seen.
qwen2.5-1.5b to qwen2.5-7b: a gain of right answers was seen.
qwen2.5-7b to qwen2.5-14b: no difference in right answers was seen; a gain of up to 6.2 points is not excluded.
qwen2.5-0.5b: expected weights_gib 0.9 to 1.1, measured 0.93.
qwen2.5-0.5b: expected right answers 170 to 260, measured 187.
qwen2.5-0.5b: expected cache_tokens 2780000 to 3000000, measured 2916352.
qwen2.5-0.5b: expected speed short/1 2.5 to 5.5, measured 5.543: not as expected.
qwen2.5-0.5b: expected speed short/64 2.5 to 6.0, measured 5.754.
qwen2.5-0.5b: expected speed long/16 4.0 to 13.0, measured 7.357.
qwen2.5-1.5b: expected weights_gib 2.85 to 3.1, measured 2.98.
qwen2.5-1.5b: expected right answers 275 to 335, measured 341: not as expected.
qwen2.5-1.5b: expected cache_tokens 1120000 to 1200000, measured 1171456.
qwen2.5-1.5b: expected speed short/1 2.0 to 3.4, measured 2.641.
qwen2.5-1.5b: expected speed short/64 2.2 to 4.6, measured 3.169.
qwen2.5-1.5b: expected speed long/16 2.8 to 5.2, measured 3.354.
qwen2.5-7b: expected right answers 384 to 390, measured 388.
qwen2.5-14b: expected weights_gib 27.4 to 27.9, measured 27.57.
qwen2.5-14b: expected right answers 390 to 415, measured 400.
qwen2.5-14b: expected cache_tokens 27000 to 36000, measured 30208.
qwen2.5-14b: expected speed short/1 0.45 to 0.6, measured 0.521.
qwen2.5-14b: expected speed short/64 0.42 to 0.6, measured 0.52.
qwen2.5-14b: expected speed long/16 0.25 to 0.55, measured 0.345.
