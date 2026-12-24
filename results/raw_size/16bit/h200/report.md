Card: h200. Plan: size_h200. Speeds are ratios to qwen2.5-7b, measured in the same run.

| Model | Billion parameters | Bits | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Long conversations at once |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b | 7.62 | 16 | ok | 14.29 | 2.09 | compiled in this run | 2,022,400 | 108.01 | 316 |
| qwen2.5-14b | 14.77 | 16 | ok | 27.57 | 2.12 | compiled in this run | 515,584 | 94.41 | 80 |
| qwen2.5-32b | 32.76 | 16 | ok | 61.04 | 2.12 | compiled in this run | 248,832 | 60.75 | 38 |


| Model | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | | Card busy, % |
|---|---|---|---|---|---|---|
| qwen2.5-7b | short/1 | 207.1 | 206.8 to 207.3 |  | baseline | 98.5 |
| qwen2.5-7b | short/4 | 794.2 | 792.1 to 795.5 |  | baseline | 99.1 |
| qwen2.5-7b | short/16 | 2,791.4 | 2,787.3 to 2,798.7 |  | baseline | 96.8 |
| qwen2.5-7b | short/32 | 4,920.0 | 4,913.7 to 4,926.3 |  | baseline | 97.0 |
| qwen2.5-7b | short/64 | 7,855.6 | 7,839.9 to 7,870.7 |  | baseline | 97.0 |
| qwen2.5-7b | long/1 | 167.1 | 167.0 to 167.3 |  | baseline | 98.3 |
| qwen2.5-7b | long/16 | 663.8 | 663.7 to 664.1 |  | baseline | 99.0 |
| qwen2.5-14b | short/1 | 111.5 | 111.5 to 111.6 | 0.54 | slower | 99.5 |
| qwen2.5-14b | short/4 | 428.5 | 428.5 to 428.5 | 0.54 | slower | 100.0 |
| qwen2.5-14b | short/16 | 1,536.3 | 1,530.5 to 1,540.3 | 0.55 | slower | 97.7 |
| qwen2.5-14b | short/32 | 2,608.9 | 2,602.9 to 2,615.3 | 0.53 | slower | 100.0 |
| qwen2.5-14b | short/64 | 3,924.5 | 3,914.5 to 3,936.8 | 0.50 | slower | 99.3 |
| qwen2.5-14b | long/1 | 87.6 | 87.6 to 87.6 | 0.52 | slower | 99.3 |
| qwen2.5-14b | long/16 | 320.1 | 319.8 to 320.6 | 0.48 | slower | 99.7 |
| qwen2.5-32b | short/1 | 54.7 | 54.7 to 54.7 | 0.26 | slower | 99.6 |
| qwen2.5-32b | short/4 | 209.3 | 209.2 to 209.5 | 0.26 | slower | 99.7 |
| qwen2.5-32b | short/16 | 738.2 | 737.6 to 739.1 | 0.26 | slower | 99.8 |
| qwen2.5-32b | short/32 | 1,244.9 | 1,242.8 to 1,247.1 | 0.25 | slower | 100.0 |
| qwen2.5-32b | short/64 | 1,901.2 | 1,899.8 to 1,902.7 | 0.24 | slower | 98.6 |
| qwen2.5-32b | long/1 | 42.7 | 42.7 to 42.7 | 0.26 | slower | 100.0 |
| qwen2.5-32b | long/16 | 152.6 | 152.6 to 152.6 | 0.23 | slower | 99.8 |


| Model | Right | Of | Replies that were not a letter | Right when asked again | Answers that changed by themselves |
|---|---|---|---|---|---|
| qwen2.5-7b | 387 | 450 | 0 | 388 | 1 |
| qwen2.5-14b | 399 | 450 | 0 | 399 | 0 |
| qwen2.5-32b | 414 | 450 | 0 | 414 | 0 |


| From | To | Right before | Right after | Lost | Gained | Net gain, points | Interval, points | p | Gain that would most likely show, points |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b | qwen2.5-14b | 387 | 399 | 16 | 28 | 2.7 | -0.7 to 6.0 | 0.096 | 5.2 |
| qwen2.5-14b | qwen2.5-32b | 399 | 414 | 10 | 25 | 3.3 | 0.4 to 6.3 | 0.017 | 4.4 |

qwen2.5-7b to qwen2.5-14b: no difference in right answers was seen; a gain of up to 6.0 points is not excluded.
qwen2.5-14b to qwen2.5-32b: a gain of right answers was seen.
qwen2.5-7b: expected right answers 384 to 390, measured 387.
qwen2.5-14b: expected weights_gib 27.4 to 27.9, measured 27.57.
qwen2.5-14b: expected right answers 390 to 415, measured 399.
qwen2.5-14b: expected cache_tokens 500000 to 530000, measured 515584.
qwen2.5-14b: expected speed short/1 0.45 to 0.62, measured 0.539.
qwen2.5-14b: expected speed short/64 0.42 to 0.62, measured 0.5.
qwen2.5-14b: expected speed long/16 0.42 to 0.62, measured 0.482.
qwen2.5-32b: expected weights_gib 60.9 to 61.5, measured 61.04.
qwen2.5-32b: expected right answers 398 to 425, measured 414.
qwen2.5-32b: expected cache_tokens 238000 to 258000, measured 248832.
qwen2.5-32b: expected speed short/1 0.2 to 0.32, measured 0.264.
qwen2.5-32b: expected speed short/64 0.18 to 0.3, measured 0.242.
qwen2.5-32b: expected speed long/16 0.18 to 0.3, measured 0.23.
