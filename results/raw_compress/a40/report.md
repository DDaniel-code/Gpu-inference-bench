Card: a40. Baseline: qwen2.5-7b, measured in the same run.

| Variant | Status | Weights in memory, GiB | Working memory, GiB | Compiled graph | Room for conversations, tokens | Same, GiB | Routine |
|---|---|---|---|---|---|---|---|
| qwen2.5-7b | ok | 14.29 | 0.53 | loaded from an earlier run | 455,680 | 24.34 | none named |
| qwen2.5-7b-gptq-int8 | ok | 8.33 | 1.03 | compiled in this run | 559,104 | 29.86 | MarlinLinearKernel |
| qwen2.5-7b-gptq-int4 | ok | 5.29 | 1.03 | compiled in this run | 615,424 | 32.87 | MarlinLinearKernel |

**The room for conversations is not compared like for like.** The baseline's graph was loaded from an earlier run and it set 0.53 GiB of working memory aside; for qwen2.5-7b-gptq-int8, qwen2.5-7b-gptq-int4 the graph was compiled in this run and 1.03 GiB were set aside. That difference comes from the start of the server, not from the bits per weight.

| Variant | Prompt / at once | Output tokens a second | Repeats from, to | Against the baseline | |
|---|---|---|---|---|---|
| qwen2.5-7b | short/1 | 35.4 | 35.4 to 35.4 |  | baseline |
| qwen2.5-7b | short/4 | 135.0 | 135.0 to 135.1 |  | baseline |
| qwen2.5-7b | short/16 | 471.3 | 471.0 to 471.5 |  | baseline |
| qwen2.5-7b | short/32 | 849.4 | 849.3 to 849.5 |  | baseline |
| qwen2.5-7b | short/64 | 1,317.0 | 1,316.1 to 1,318.1 |  | baseline |
| qwen2.5-7b | long/1 | 27.9 | 27.9 to 27.9 |  | baseline |
| qwen2.5-7b | long/16 | 101.5 | 101.5 to 101.5 |  | baseline |
| qwen2.5-7b-gptq-int8 | short/1 | 66.7 | 66.7 to 66.8 | 1.88 | faster |
| qwen2.5-7b-gptq-int8 | short/4 | 246.1 | 246.1 to 246.1 | 1.82 | faster |
| qwen2.5-7b-gptq-int8 | short/16 | 736.6 | 736.3 to 736.8 | 1.56 | faster |
| qwen2.5-7b-gptq-int8 | short/32 | 1,098.2 | 1,097.7 to 1,098.7 | 1.29 | faster |
| qwen2.5-7b-gptq-int8 | short/64 | 1,425.6 | 1,424.6 to 1,426.5 | 1.08 | faster |
| qwen2.5-7b-gptq-int8 | long/1 | 39.7 | 39.6 to 39.7 | 1.42 | faster |
| qwen2.5-7b-gptq-int8 | long/16 | 84.4 | 84.3 to 84.5 | 0.83 | slower |
| qwen2.5-7b-gptq-int4 | short/1 | 106.5 | 106.5 to 106.5 | 3.00 | faster |
| qwen2.5-7b-gptq-int4 | short/4 | 388.5 | 388.5 to 388.6 | 2.88 | faster |
| qwen2.5-7b-gptq-int4 | short/16 | 1,099.9 | 1,099.1 to 1,100.9 | 2.33 | faster |
| qwen2.5-7b-gptq-int4 | short/32 | 1,555.8 | 1,541.8 to 1,562.9 | 1.83 | faster |
| qwen2.5-7b-gptq-int4 | short/64 | 1,893.0 | 1,891.6 to 1,894.5 | 1.44 | faster |
| qwen2.5-7b-gptq-int4 | long/1 | 57.7 | 57.7 to 57.8 | 2.07 | faster |
| qwen2.5-7b-gptq-int4 | long/16 | 109.0 | 108.7 to 109.5 | 1.07 | faster |

| Variant | Right before | Right after | Lost | Gained | Net loss, points | Interval, points | p | Loss that would most likely show, points |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-gptq-int8 | 387 | 386 | 2 | 1 | 0.2 | -0.8 to 1.2 | 1.000 | 2.4 |
| qwen2.5-7b-gptq-int4 | 387 | 389 | 8 | 10 | -0.4 | -2.6 to 1.7 | 0.815 | 4.4 |

qwen2.5-7b: asked twice, 0 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int8: no difference in right answers was seen; a loss of up to 1.2 points is not excluded.
qwen2.5-7b-gptq-int8: asked twice, 1 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int8: expected weights_gib 8.1 to 8.7, measured 8.33.
qwen2.5-7b-gptq-int8: expected speed short/1 1.2 to 1.6, measured 1.883: not as expected.
qwen2.5-7b-gptq-int8: expected speed short/64 0.9 to 1.4, measured 1.082.
qwen2.5-7b-gptq-int8: expected speed long/16 0.7 to 1.2, measured 0.832.
qwen2.5-7b-gptq-int8: expected net_lost -4 to 5, measured 1.
qwen2.5-7b-gptq-int4: no difference in right answers was seen; a loss of up to 1.7 points is not excluded.
qwen2.5-7b-gptq-int4: asked twice, 0 of 450 answers changed by themselves.
qwen2.5-7b-gptq-int4: expected weights_gib 5.0 to 5.7, measured 5.29.
qwen2.5-7b-gptq-int4: expected speed short/1 1.6 to 2.2, measured 3.004: not as expected.
qwen2.5-7b-gptq-int4: expected speed short/64 0.9 to 1.6, measured 1.437.
qwen2.5-7b-gptq-int4: expected speed long/16 0.7 to 1.3, measured 1.075.
qwen2.5-7b-gptq-int4: expected net_lost 0 to 13, measured -2: not as expected.
