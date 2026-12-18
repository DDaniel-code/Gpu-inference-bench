Card: a100. Baseline: qwen2.5-7b, measured in the same run.

| Variant | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Routine |
|---|---|---|---|---|---|---|---|
| qwen2.5-7b | ok | 14.29 | 0.53 | loaded from an earlier run | 371,712 | 19.85 | none named |
| qwen2.5-7b-gptq-int8 | ok | 8.33 | 1.03 | compiled in this run | 475,136 | 25.38 | MarlinLinearKernel |
| qwen2.5-7b-gptq-int4 | ok | 5.29 | 1.03 | compiled in this run | 531,456 | 28.38 | MarlinLinearKernel |

**The room for conversations is not compared like for like.** The baseline's graph was loaded from an earlier run and it set 0.53 GiB of working memory aside; for qwen2.5-7b-gptq-int8, qwen2.5-7b-gptq-int4 the graph was compiled in this run and 1.03 GiB were set aside. That difference comes from the start of the server, not from the bits per weight.

| Variant | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | |
|---|---|---|---|---|---|
| qwen2.5-7b | short/1 | 80.7 | 80.7 to 80.7 |  | baseline |
| qwen2.5-7b | short/4 | 319.0 | 319.0 to 319.0 |  | baseline |
| qwen2.5-7b | short/16 | 1,096.0 | 1,095.1 to 1,096.5 |  | baseline |
| qwen2.5-7b | short/32 | 1,852.2 | 1,851.9 to 1,852.4 |  | baseline |
| qwen2.5-7b | short/64 | 2,824.5 | 2,822.8 to 2,826.2 |  | baseline |
| qwen2.5-7b | long/1 | 62.9 | 62.9 to 62.9 |  | baseline |
| qwen2.5-7b | long/16 | 229.8 | 229.8 to 229.8 |  | baseline |
| qwen2.5-7b-gptq-int8 | short/1 | 128.0 | 128.0 to 128.0 | 1.59 | faster |
| qwen2.5-7b-gptq-int8 | short/4 | 469.2 | 469.1 to 469.3 | 1.47 | faster |
| qwen2.5-7b-gptq-int8 | short/16 | 1,429.8 | 1,429.0 to 1,430.2 | 1.30 | faster |
| qwen2.5-7b-gptq-int8 | short/32 | 2,193.5 | 2,192.8 to 2,194.0 | 1.18 | faster |
| qwen2.5-7b-gptq-int8 | short/64 | 2,766.4 | 2,766.2 to 2,766.7 | 0.98 | no clear difference |
| qwen2.5-7b-gptq-int8 | long/1 | 78.0 | 78.0 to 78.0 | 1.24 | faster |
| qwen2.5-7b-gptq-int8 | long/16 | 176.2 | 176.1 to 176.2 | 0.77 | slower |
| qwen2.5-7b-gptq-int4 | short/1 | 180.1 | 180.0 to 180.2 | 2.23 | faster |
| qwen2.5-7b-gptq-int4 | short/4 | 650.3 | 650.3 to 650.4 | 2.04 | faster |
| qwen2.5-7b-gptq-int4 | short/16 | 1,899.8 | 1,899.6 to 1,899.9 | 1.73 | faster |
| qwen2.5-7b-gptq-int4 | short/32 | 2,767.3 | 2,766.5 to 2,768.4 | 1.49 | faster |
| qwen2.5-7b-gptq-int4 | short/64 | 3,259.5 | 3,258.6 to 3,260.3 | 1.15 | faster |
| qwen2.5-7b-gptq-int4 | long/1 | 102.2 | 102.2 to 102.3 | 1.63 | faster |
| qwen2.5-7b-gptq-int4 | long/16 | 210.6 | 210.6 to 210.7 | 0.92 | slower |

| Variant | Right before | Right after | Lost | Gained | Net loss, points | Interval, points | p | Loss that would most likely show, points |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int8 | 388 | 386 | 2 | 0 | 0.4 | -0.4 to 1.3 | 0.500 | 2.4 |
| qwen2.5-7b-gptq-int4 | 388 | 388 | 9 | 9 | 0.0 | -2.2 to 2.2 | 1.000 | 4.3 |

qwen2.5-7b: asked twice, 2 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int8: no difference in right answers was seen; a loss of up to 1.3 points is not excluded.
qwen2.5-7b-gptq-int8: asked twice, 0 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int8: expected weights_gib 8.1 to 8.7, measured 8.33.
qwen2.5-7b-gptq-int8: expected speed short/1 1.2 to 1.6, measured 1.586.
qwen2.5-7b-gptq-int8: expected speed short/64 0.9 to 1.4, measured 0.979.
qwen2.5-7b-gptq-int8: expected speed long/16 0.7 to 1.2, measured 0.767.
qwen2.5-7b-gptq-int8: expected net_lost -4 to 5, measured 2.
qwen2.5-7b-gptq-int4: no difference in right answers was seen; a loss of up to 2.2 points is not excluded.
qwen2.5-7b-gptq-int4: asked twice, 1 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int4: expected weights_gib 5.0 to 5.7, measured 5.29.
qwen2.5-7b-gptq-int4: expected speed short/1 1.6 to 2.2, measured 2.232: not as expected.
qwen2.5-7b-gptq-int4: expected speed short/64 0.9 to 1.6, measured 1.154.
qwen2.5-7b-gptq-int4: expected speed long/16 0.7 to 1.3, measured 0.917.
qwen2.5-7b-gptq-int4: expected net_lost 0 to 13, measured 0.
