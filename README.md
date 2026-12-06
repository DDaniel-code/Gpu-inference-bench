# gpu-inference-bench

A small, reproducible benchmark of self-hosted 7B-8B instruct models on three AWS GPUs, with three
GPUs of a shared research cluster measured the same way for comparison.

**Question.** If you serve a 7B-8B instruct model yourself, which of NVIDIA L4, A10G and L40S gives
the best speed and the lowest cost per token, how much does the serving engine matter (vLLM against
plain Hugging Face Transformers), and do the answers change with the model, the concurrency and the
prompt length?

The AWS cards were measured on 2026-12-03 (the last one finished at 00:42 UTC on 2026-12-04), the
cluster cards from 2026-12-04 to 2026-12-06.
Raw per-request records, the per-cell summary and the script that draws every figure are in this
repository; nothing is quoted from elsewhere.

**Contents:** [Findings](#findings) · [Result tables](#result-tables) · [Method](#what-is-measured) ·
[Limitations](#limitations) · [Reproduce](#reproduce)

## Findings

**Measured:** NVIDIA L4 (`g6.xlarge`), A10G (`g5.xlarge`) and L40S (`g6e.xlarge`), one on-demand
instance each in AWS us-east-1, all within ten hours and with the same image, driver, package
versions and harness commit. Findings 1 to 9 are about these three cards. Three cards of a
shared cluster, an A40 48 GB, an A100 40 GB and an H200 141 GB, were measured afterwards without a
price; they are in finding 10 and in the tables. Unless a line says otherwise, numbers are
for Qwen2.5-7B-Instruct on vLLM with 128 output tokens per request, and *cost* is USD per million
output tokens at the on-demand price ($0.8048, $1.006 and $1.861 per hour).

**Short answer.** Use vLLM. For short prompts the A10G and the L40S cost the same per token within
4 %, and the L4 costs 25 % more than the A10G. For 2k and 6k-token prompts under load the L40S is
33 to 38 % cheaper than either 24 GB card and is the only one that keeps time to first token in
seconds. The L4 has the lowest hourly price but was not the cheapest per token in any cell.

1. **Speed: L40S, then A10G, then L4, in all 42 vLLM cells.** For Qwen2.5 the L40S delivers 2.7 to
   3.8 times the L4's throughput and 1.6 to 2.8 times the A10G's; the A10G delivers 1.3 to 1.7 times
   the L4's. (Over all three models the L40S reaches up to 6.0 and 4.1 times, in cells where the
   24 GB cards run out of cache memory; see finding 7.) One request at a time decodes at
   17.7 / 30.6 / 49.3 tokens/s (L4 / A10G / L40S). With 64 concurrent 256-token requests the totals
   are 623 / 976 / 1,732 output tokens/s.

2. **Cost per token: it depends on prompt length.**

   | Best cell per GPU | L4 | A10G | L40S |
   |---|---:|---:|---:|
   | 256-token prompts | $0.359 | **$0.286** | $0.298 |
   | 2k-token prompts | $1.49 | $1.38 | **$0.926** |
   | 6k-token prompts | $4.41 | $4.23 | **$2.78** |

   Over all three models, the A10G is the cheapest card in 20 of the 42 vLLM cells: every cell with
   one request at a time, 13 of the 15 short-prompt cells, and Qwen2.5 with four 2k prompts (1.4 %
   ahead of the L40S). The L40S is the cheapest in the other 22: all remaining 2k and 6k cells with
   4 or more concurrent requests, and 64 short requests for Hermes 3 and Granite. The A10G is 4 to
   29 % cheaper than the L4 in every cell, the L40S 16 to 61 % cheaper than the L4 in every cell.

3. **Concurrency matters more than the card.** One short request at a time costs $9.29 to $12.72;
   64 at a time cost $0.29 to $0.36, a factor of 32 to 36 on each card. Throughput for short prompts
   was still rising at the highest level tested (48 to 60 % more at 64 than at 32) on all three
   cards, so the short-prompt maxima are lower bounds and the A10G / L40S order for short prompts is
   not settled by this run.

4. **For long prompts, memory decides.** After loading 15 GB of weights, vLLM has 4.4 GiB left for
   key/value caches on the 24 GB cards (71,680 tokens for Qwen2.5: about 33 prompts of 2k tokens or
   11 of 6k) and 24.5 GiB on the L40S (447,488 tokens). On the 24 GB cards throughput stops rising
   once that is full (2k prompts: 150 and 203 tokens/s at 32, 149 and 200 at 64) and the remaining
   requests wait: with 32 concurrent 6k prompts the median time to first token is 55 s (L4) and 42 s
   (A10G) against 1.3 s on the L40S, which serves 2.8 times the A10G's throughput for 1.85 times
   the price.

5. **With a latency limit** (95th-percentile time to first token under 2 s, Table 2) the L40S holds
   all 64 short requests ($0.298), the A10G 32 ($0.424), the L4 16 ($0.955). For 6k prompts the
   24 GB cards can take one request at a time ($12.6 and $16.0), the L40S four ($4.94). For 2k
   prompts the A10G and the L40S both stop at 4 ($3.38 and $3.43); concurrency 8 was not tested.

6. **Engine: vLLM is 1.1 to 3.0 times faster than the Transformers baseline, and the gap grows
   with load.** One request at a time: 1.06 to 1.22 times. 32 short requests: 1.65 to 1.71 times.
   Long prompts: 1.9 to 2.2 times at 4 concurrent 6k prompts, 2.8 times (32 at 2k) and 3.0 times
   (16 at 6k) on the L40S. The baseline, which batches without continuous batching, ran out of memory
   on the 24 GB cards with 16 or more 2k or 6k prompts and on the L40S with 32 6k prompts; vLLM
   completed every cell. Best cell against best cell, vLLM is 2.5 to 2.7 times cheaper for short
   prompts, 3.2 to 4.5 times for 2k and 2.6 to 3.2 times for 6k. The engine matters as much as the
   card: vLLM on the L4 ($0.359 / $1.49 / $4.41) costs about half of Transformers on the L40S
   ($0.817 / $2.99 / $8.78).

7. **Models: same order of cards for all three; Qwen2.5-7B is the fastest and scored highest.**
   Accuracy on the 450 questions is 86 % for Qwen2.5 against 74 to 76 % for Hermes 3 and Granite 3.3
   (the difference between those two is inside the interval). With short prompts Hermes 3 reaches
   83 to 98 % of Qwen2.5's throughput and Granite 52 to 90 %. At the two highest concurrency levels
   with 2k and 6k prompts on the 24 GB cards they fall to 55 to 64 % and 35 to 45 %: their
   key/value caches need about 2.3 and 2.9 times the memory per token (25,600 and 23,040 tokens fit
   instead of 71,680), and Granite's tokenizer makes 23 % more tokens from the same text. In the
   same cells on the L40S they reach 84 to 90 % and 56 to 65 %, so the larger card helps the heavier
   models most: Granite with 6k prompts goes from 26.3 tokens/s and $10.6 on the A10G to
   105 tokens/s and $4.93.

8. **The card does not change the answers.** Per model, the number of correct answers differs by at
   most 2 of 450 between the three cards (387 / 388 / 388, 336 / 335 / 337, 342 / 341 / 340); greedy
   decoding is not bit-identical across GPU types.

9. **Spread and power.** The three repeats of a cell agree closely: standard deviation over mean has
   a median of 0.02 % and a maximum of 2.1 %. This is timing jitter only (see Limitations). The L4
   runs at its 72 W limit throughout; at 64 short requests it produces 8.7 output tokens per joule
   against 6.4 (L40S) and 4.1 (A10G). Power is not billed on AWS and is not in the cost.

10. **Cluster cards: A40 48 GB, A100 40 GB and H200 141 GB (no price, so no cost).** Same plan,
    models, package versions and job shape (one GPU, 4 CPU cores), run as batch jobs on NCSA Delta;
    Limitations lists what differs from the AWS runs.
    - *Speed.* The order is L4, A10G, A40, L40S, A100, H200 in all 42 vLLM cells. Against the L40S
      the A40 delivers 0.54 to 0.78 times the throughput, the A100 1.3 to 1.7 times and the H200
      3.8 to 4.8 times; the A40 is 1.2 to 2.3 times as fast as the A10G. For Qwen2.5 one request at
      a time decodes at 35.4, 80.5 and 220 tokens/s (A40, A100, H200); 64 concurrent short requests
      total 1,313, 2,836 and 7,992 tokens/s, 53 to 55 % more than 32, so these maxima are lower
      bounds as well.
    - *Latency.* With time to first token under 2 s at the 95th percentile the H200 holds 32
      concurrent 2k-token prompts (1,931 tokens/s); every other card holds 4 or fewer.
    - *Memory is not the whole story.* The A40 has exactly the L40S's key/value cache (447,488
      tokens for Qwen2.5) and 54 to 78 % of its speed, so it keeps long prompts moving where the
      24 GB cards queue (32 concurrent 6k prompts: median time to first token 2.4 s, against 42 s on
      the A10G) but not as fast. The A100 has less memory than the L40S (20.0 GiB of cache, 364,544
      tokens, against 24.5 GiB) and is faster in every cell. The H200 keeps 108.7 GiB (2,022,400
      tokens).
    - *Models.* Same picture as on the L40S: on the H200 Hermes 3 reaches 86 to 92 % of Qwen2.5's
      throughput and Granite 58 to 79 %.
    - *Engine.* The Transformers baseline gains much less from a faster card than vLLM. With one
      request at a time it is 10 to 15 % faster on the A100 than on the L40S and 2.0 to 2.1 times
      faster on the H200, where vLLM is 55 to 64 % and 4.3 to 4.5 times faster; its GPU utilisation
      falls from 91 % (L40S) to 74 % and 61 %. vLLM's lead is 1.1 to 2.4 times on the A40, 1.6 to
      3.1 times on the A100 and 2.5 to 4.3 times on the H200. The
      baseline runs out of memory with 32 6k prompts on the A40 and the A100, as on the L40S; the
      H200 is the only card on which it completed every cell.
    - *The baseline on the H200 is slower the first time it sees a prompt.* In every cell the first
      timed repeat was 11 to 41 % slower than the other two (median 16 %), which agree within 3 %.
      Both runs of this stage, a day apart, show it. The table values are the mean of the three
      repeats as everywhere else, which is 5 % (median, at most 14 %) below the later two;
      `cells.csv` has the minimum and maximum. On no other card, and in no vLLM cell, is the first
      repeat more than 3 % slower than the fastest; the cause was not investigated.
    - *Answers.* Per model, the number of correct answers stays within 3 of 450 over all six cards
      (Qwen2.5 386 to 388, Hermes 3 335 to 338, Granite 340 to 343).
    - *Power.* At 64 short requests the A40 draws 299 W for 4.4 output tokens per joule, the A100
      360 W for 7.9 and the H200 663 W for 12.1.

The instance types are sold as 24 GB (L4, A10G) and 48 GB (L40S); the driver reports 23,034, 23,028
and 46,068 MiB. The whole plan took 4 h 13 min on the L4, 2 h 54 min on the A10G and 1 h 19 min on
the L40S.

## Result tables

Generated from `results/summary/*.csv` by `scripts/readme_tables.py`. A *cell* is one combination of
GPU, model, engine, prompt length and concurrency; every cell is the mean of three timed repeats.
All cells, with standard deviations and both percentiles, are in `results/summary/cells.csv`.

<!-- tables:begin (scripts/readme_tables.py) -->

**Runs.** One instance per GPU type ran the whole plan once. The cluster cards ran the same plan as one or more batch jobs, each continuing where the last stopped.

| GPU | Where | Reported name | Memory | Driver | Started (UTC) | Finished (UTC) | Jobs | Stages measured |
|---|---|---|---|---|---|---|---|---|
| L4 | `g6.xlarge`, us-east-1d | NVIDIA L4 | 23,034 MiB | 620.70.06 | 2026-12-03 14:55 | 2026-12-03 19:09 | 1 | 4 of 4 |
| A10G | `g5.xlarge`, us-east-1f | NVIDIA A10G | 23,028 MiB | 620.70.06 | 2026-12-03 14:58 | 2026-12-03 17:53 | 1 | 4 of 4 |
| L40S | `g6e.xlarge`, us-east-1b | NVIDIA L40S | 46,068 MiB | 620.70.06 | 2026-12-03 23:22 | 2026-12-04 00:42 | 1 | 4 of 4 |
| A40 | NCSA Delta | NVIDIA A40 | 46,068 MiB | 595.71.05 | 2026-12-06 10:04 | 2026-12-06 12:11 | 1 | 4 of 4 |
| A100 | NCSA Delta | NVIDIA A100-SXM4-40GB | 40,960 MiB | 595.71.05 | 2026-12-04 16:47 | 2026-12-05 08:42 | 2 | 4 of 4 |
| H200 | NCSA Delta | NVIDIA H200 | 143,771 MiB | 595.71.05 | 2026-12-04 14:27 | 2026-12-05 18:32 | 3 | 4 of 4 |

**Table 1. Highest throughput per GPU and prompt length** (Qwen2.5-7B, vLLM). Cost is the on-demand price divided by this throughput; cluster cards have no price.

| Prompt tokens | GPU | Best concurrency | Output tokens/s | USD per 1M output tokens | TTFT p50 / p95 (s) | End-to-end p50 / p95 (s) |
|---|---|---:|---:|---:|---:|---:|
| 256 | L4 | 64 | 623 | $0.359 | 1.61 / 4.38 | 13.0 / 15.6 |
| 256 | A10G | 64 | 976 | $0.286 | 1.35 / 3.70 | 8.28 / 10.6 |
| 256 | L40S | 64 | 1,732 | $0.298 | 0.478 / 1.30 | 4.65 / 5.39 |
| 256 | A40 | 64 | 1,313 | – | 0.834 / 2.27 | 6.14 / 7.55 |
| 256 | A100 | 64 | 2,836 | – | 0.420 / 1.03 | 2.84 / 3.42 |
| 256 | H200 | 64 | 7,992 | – | 0.228 / 0.373 | 1.02 / 1.04 |
| 2k | L4 | 32 | 150 | $1.49 | 2.34 / 16.8 | 26.3 / 41.5 |
| 2k | A10G | 32 | 203 | $1.38 | 1.97 / 14.1 | 19.6 / 32.4 |
| 2k | L40S | 64 | 558 | $0.926 | 0.907 / 9.92 | 13.8 / 23.3 |
| 2k | A40 | 64 | 313 | – | 1.79 / 18.9 | 25.2 / 43.7 |
| 2k | A100 | 64 | 709 | – | 0.781 / 8.29 | 11.1 / 19.2 |
| 2k | H200 | 64 | 2,209 | – | 0.736 / 2.72 | 3.67 / 5.61 |
| 6k | L4 | 32 | 50.7 | $4.41 | 55.0 / 68.0 | 73.9 / 92.2 |
| 6k | A10G | 32 | 66.1 | $4.23 | 42.4 / 53.4 | 57.3 / 71.8 |
| 6k | L40S | 32 | 186 | $2.78 | 1.28 / 16.5 | 20.7 / 37.1 |
| 6k | A40 | 32 | 103 | – | 2.44 / 30.7 | 38.4 / 69.2 |
| 6k | A100 | 32 | 237 | – | 1.22 / 13.5 | 16.6 / 30.0 |
| 6k | H200 | 32 | 755 | – | 0.773 / 4.34 | 5.35 / 8.96 |

**Table 2. The same with a latency limit** (Qwen2.5-7B, vLLM): the highest-throughput cell whose 95th-percentile time to first token stays under 2 s. Concurrency was tested at 1, 4, 16, 32 and 64 only.

| Prompt tokens | GPU | Concurrency | Output tokens/s | USD per 1M output tokens | TTFT p95 (s) |
|---|---|---:|---:|---:|---:|
| 256 | L4 | 16 | 234 | $0.955 | 1.16 |
| 256 | A10G | 32 | 659 | $0.424 | 1.88 |
| 256 | L40S | 64 | 1,732 | $0.298 | 1.30 |
| 256 | A40 | 32 | 848 | – | 1.14 |
| 256 | A100 | 64 | 2,836 | – | 1.03 |
| 256 | H200 | 64 | 7,992 | – | 0.373 |
| 2k | L4 | 1 | 16.3 | $13.7 | 0.621 |
| 2k | A10G | 4 | 82.7 | $3.38 | 1.89 |
| 2k | L40S | 4 | 151 | $3.43 | 0.638 |
| 2k | A40 | 4 | 105 | – | 1.16 |
| 2k | A100 | 4 | 247 | – | 0.518 |
| 2k | H200 | 32 | 1,931 | – | 1.44 |
| 6k | L4 | 1 | 14.0 | $16.0 | 1.80 |
| 6k | A10G | 1 | 22.1 | $12.6 | 1.56 |
| 6k | L40S | 4 | 105 | $4.94 | 1.94 |
| 6k | A40 | 1 | 27.8 | – | 0.966 |
| 6k | A100 | 4 | 156 | – | 1.58 |
| 6k | H200 | 4 | 431 | – | 0.579 |

**Table 3. vLLM against the Transformers baseline** (Qwen2.5-7B), output tokens/s.

| Prompt tokens | Concurrency | L4: Transformers / vLLM / ratio | A10G: Transformers / vLLM / ratio | L40S: Transformers / vLLM / ratio | A40: Transformers / vLLM / ratio | A100: Transformers / vLLM / ratio | H200: Transformers / vLLM / ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 16.5 / 17.6 / 1.06x | 27.2 / 30.1 / 1.11x | 40.1 / 49.0 / 1.22x | 31.7 / 35.4 / 1.12x | 43.9 / 80.5 / 1.83x | 84.8 / 220 / 2.59x |
| 256 | 4 | 56.1 / 66.4 / 1.18x | 92.5 / 114 / 1.23x | 135 / 184 / 1.36x | 109 / 135 / 1.24x | 153 / 319 / 2.09x | 296 / 846 / 2.86x |
| 256 | 16 | 167 / 234 / 1.40x | 269 / 384 / 1.43x | 432 / 672 / 1.55x | 324 / 471 / 1.45x | 520 / 1,096 / 2.11x | 1,062 / 2,950 / 2.78x |
| 256 | 32 | 238 / 394 / 1.65x | 391 / 659 / 1.68x | 633 / 1,082 / 1.71x | 490 / 848 / 1.73x | 808 / 1,857 / 2.30x | 1,648 / 5,170 / 3.14x |
| 2k | 1 | 15.3 / 16.3 / 1.07x | 24.7 / 27.4 / 1.11x | 38.1 / 46.1 / 1.21x | 29.4 / 32.9 / 1.12x | 42.1 / 73.2 / 1.74x | 74.5 / 205 / 2.76x |
| 2k | 4 | 33.4 / 52.3 / 1.57x | 53.4 / 82.7 / 1.55x | 92.8 / 151 / 1.63x | 66.0 / 105 / 1.59x | 109 / 247 / 2.27x | 217 / 666 / 3.06x |
| 2k | 16 | out of memory / 119 / – | out of memory / 168 / – | 150 / 374 / 2.49x | 110 / 229 / 2.08x | 190 / 543 / 2.86x | 424 / 1,509 / 3.56x |
| 2k | 32 | out of memory / 150 / – | out of memory / 203 / – | 173 / 480 / 2.77x | 131 / 292 / 2.22x | 225 / 673 / 2.99x | 463 / 1,931 / 4.17x |
| 6k | 1 | 12.9 / 14.0 / 1.09x | 19.7 / 22.1 / 1.12x | 33.1 / 40.4 / 1.22x | 24.5 / 27.8 / 1.14x | 38.2 / 62.8 / 1.64x | 69.0 / 176 / 2.54x |
| 6k | 4 | 16.5 / 34.6 / 2.10x | 25.3 / 49.0 / 1.93x | 47.2 / 105 / 2.22x | 32.1 / 67.7 / 2.11x | 55.9 / 156 / 2.80x | 119 / 431 / 3.61x |
| 6k | 16 | out of memory / 49.7 / – | out of memory / 64.9 / – | 58.9 / 174 / 2.95x | 41.9 / 102 / 2.44x | 74.1 / 228 / 3.08x | 163 / 672 / 4.12x |
| 6k | 32 | out of memory / 50.7 / – | out of memory / 66.1 / – | out of memory / 186 / – | out of memory / 103 / – | out of memory / 237 / – | 176 / 755 / 4.28x |

**Table 4. Models** (vLLM): highest throughput and its cost per prompt length, the number of tokens vLLM could keep in its key/value cache after loading the weights, and accuracy on the 450 questions.

| Model | GPU | 256-token prompts: tokens/s (USD per 1M) | 2k-token prompts: tokens/s (USD per 1M) | 6k-token prompts: tokens/s (USD per 1M) | Key/value cache (tokens) | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B | L4 | 623 ($0.359) | 150 ($1.49) | 50.7 ($4.41) | 71,680 | 86.0 % |
| Qwen2.5-7B | A10G | 976 ($0.286) | 203 ($1.38) | 66.1 ($4.23) | 71,680 | 86.2 % |
| Qwen2.5-7B | L40S | 1,732 ($0.298) | 558 ($0.926) | 186 ($2.78) | 447,488 | 86.2 % |
| Qwen2.5-7B | A40 | 1,313 | 313 | 103 | 447,488 | 86.0 % |
| Qwen2.5-7B | A100 | 2,836 | 709 | 237 | 364,544 | 85.8 % |
| Qwen2.5-7B | H200 | 7,992 | 2,209 | 755 | 2,022,400 | 86.0 % |
| Hermes-3 (Llama-3.1-8B) | L4 | 522 ($0.428) | 87.2 ($2.57) | 29.2 ($7.66) | 25,600 | 74.7 % |
| Hermes-3 (Llama-3.1-8B) | A10G | 809 ($0.345) | 127 ($2.19) | 42.2 ($6.63) | 25,600 | 74.4 % |
| Hermes-3 (Llama-3.1-8B) | L40S | 1,649 ($0.313) | 486 ($1.06) | 157 ($3.30) | 190,464 | 74.9 % |
| Hermes-3 (Llama-3.1-8B) | A40 | 1,140 | 266 | 86.3 | 190,464 | 74.9 % |
| Hermes-3 (Llama-3.1-8B) | A100 | 2,423 | 618 | 204 | 154,112 | 74.9 % |
| Hermes-3 (Llama-3.1-8B) | H200 | 6,928 | 1,905 | 648 | 881,664 | 75.1 % |
| Granite-3.3-8B | L4 | 340 ($0.658) | 61.1 ($3.66) | 17.9 ($12.5) | 23,040 | 76.0 % |
| Granite-3.3-8B | A10G | 505 ($0.554) | 90.7 ($3.08) | 26.3 ($10.6) | 23,040 | 75.8 % |
| Granite-3.3-8B | L40S | 1,408 ($0.367) | 327 ($1.58) | 105 ($4.93) | 154,624 | 75.6 % |
| Granite-3.3-8B | A40 | 914 | 182 | 60.0 | 154,624 | 75.8 % |
| Granite-3.3-8B | A100 | 2,176 | 420 | 140 | 125,440 | 76.2 % |
| Granite-3.3-8B | H200 | 5,595 | 1,338 | 441 | 711,680 | 76.0 % |

**Table 5. Quality check**, 450 questions, greedy decoding.

| Model | GPU | Correct | Accuracy | 95 % interval | Easy (ARC-Easy) | Medium (ARC-Challenge) | Hard (MMLU) | Unparsable answers |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | L4 | 387 / 450 | 86.0 % | 82.5 – 88.9 % | 95.3 % | 87.3 % | 75.3 % | 0 |
| Qwen2.5-7B | A10G | 388 / 450 | 86.2 % | 82.7 – 89.1 % | 95.3 % | 88.0 % | 75.3 % | 0 |
| Qwen2.5-7B | L40S | 388 / 450 | 86.2 % | 82.7 – 89.1 % | 95.3 % | 88.0 % | 75.3 % | 0 |
| Qwen2.5-7B | A40 | 387 / 450 | 86.0 % | 82.5 – 88.9 % | 95.3 % | 88.0 % | 74.7 % | 0 |
| Qwen2.5-7B | A100 | 386 / 450 | 85.8 % | 82.2 – 88.7 % | 95.3 % | 87.3 % | 74.7 % | 0 |
| Qwen2.5-7B | H200 | 387 / 450 | 86.0 % | 82.5 – 88.9 % | 95.3 % | 87.3 % | 75.3 % | 0 |
| Hermes-3 (Llama-3.1-8B) | L4 | 336 / 450 | 74.7 % | 70.5 – 78.5 % | 88.7 % | 71.3 % | 64.0 % | 0 |
| Hermes-3 (Llama-3.1-8B) | A10G | 335 / 450 | 74.4 % | 70.2 – 78.3 % | 88.7 % | 71.3 % | 63.3 % | 0 |
| Hermes-3 (Llama-3.1-8B) | L40S | 337 / 450 | 74.9 % | 70.7 – 78.7 % | 88.7 % | 71.3 % | 64.7 % | 0 |
| Hermes-3 (Llama-3.1-8B) | A40 | 337 / 450 | 74.9 % | 70.7 – 78.7 % | 88.7 % | 71.3 % | 64.7 % | 0 |
| Hermes-3 (Llama-3.1-8B) | A100 | 337 / 450 | 74.9 % | 70.7 – 78.7 % | 88.7 % | 71.3 % | 64.7 % | 0 |
| Hermes-3 (Llama-3.1-8B) | H200 | 338 / 450 | 75.1 % | 70.9 – 78.9 % | 88.7 % | 72.0 % | 64.7 % | 0 |
| Granite-3.3-8B | L4 | 342 / 450 | 76.0 % | 71.8 – 79.7 % | 86.7 % | 80.7 % | 60.7 % | 0 |
| Granite-3.3-8B | A10G | 341 / 450 | 75.8 % | 71.6 – 79.5 % | 86.7 % | 80.7 % | 60.0 % | 0 |
| Granite-3.3-8B | L40S | 340 / 450 | 75.6 % | 71.4 – 79.3 % | 86.7 % | 80.0 % | 60.0 % | 0 |
| Granite-3.3-8B | A40 | 341 / 450 | 75.8 % | 71.6 – 79.5 % | 86.7 % | 80.7 % | 60.0 % | 0 |
| Granite-3.3-8B | A100 | 343 / 450 | 76.2 % | 72.1 – 79.9 % | 86.7 % | 81.3 % | 60.7 % | 0 |
| Granite-3.3-8B | H200 | 342 / 450 | 76.0 % | 71.8 – 79.7 % | 86.7 % | 80.7 % | 60.7 % | 0 |

<!-- tables:end -->

### Figures

![All measured GPUs: throughput and time to first token](figures/speed_all_gpus.png)

The figures below show the three AWS cards, which have a price.

| | |
|---|---|
| ![Throughput against concurrency](figures/throughput_vs_concurrency.png) | ![Latency against concurrency](figures/latency_vs_concurrency.png) |
| ![Cost per million output tokens](figures/cost_per_million_tokens.png) | ![vLLM against Transformers](figures/vllm_vs_transformers.png) |
| ![Throughput against prompt length](figures/throughput_vs_prompt_length.png) | ![Models](figures/models_throughput.png) |

![Accuracy against cost and speed](figures/accuracy_vs_cost.png)

## What is measured

| | |
|---|---|
| GPUs | L4 24 GB (`g6.xlarge`), A10G 24 GB (`g5.xlarge`), L40S 48 GB (`g6e.xlarge`); one GPU, 4 vCPUs each; AWS us-east-1, on-demand. For comparison, without a price: A40 48 GB, A100 40 GB and H200 141 GB in batch jobs on a shared cluster (NCSA Delta), one GPU and 4 CPU cores per job |
| Models | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (primary), [Hermes-3-Llama-3.1-8B](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B), [Granite-3.3-8B-Instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct); pinned revisions in `configs/models.yaml`; bf16, no quantisation |
| Engines | vLLM 0.34.0 OpenAI-compatible server with streaming (all models); Transformers 5.22.2 `generate()` baseline (primary model) |
| Load | closed loop with 1, 4, 16, 32, 64 concurrent requests |
| Prompts | three lengths: about 256, 2k and 6k tokens; 128 generated tokens per request; greedy decoding |
| Repeats | per cell: one untimed warm-up round, then three timed repeats |
| Quality | 450 multiple-choice questions with answer keys on a three-step difficulty ladder |

A *cell* is one combination of GPU, model, engine, prompt length and concurrency.

### Metrics

All times are taken by the client with a monotonic clock.

- **Time to first token (TTFT):** request sent until the first stream chunk that contains generated text.
- **End-to-end latency:** request sent until the stream ends.
- **Output tokens/s per request:** generated tokens divided by end-to-end latency. The decode rate
  (tokens after the first, divided by the time after the first) is reported separately.
- **Aggregate output tokens/s:** all tokens generated in a repeat divided by the repeat's wall time.
  This is the number that decides cost.
- **Cost per million output tokens:** hourly instance price / (aggregate tokens/s x 3600) x 10^6.
- **GPU utilisation, memory and power:** `nvidia-smi` sampled every 0.5 s during each repeat.

Median and 95th percentile pool the requests of the three repeats; throughput and cost are the mean
of the three repeats with their standard deviation. Token counts come from the server's `usage`
block. Every result directory records the GPU name, driver, instance type, image, package versions,
model revision, server command line and checksums of the prompts (`env.json`, `stage.json`).

### Design decisions worth knowing

- **Same inputs everywhere.** Prompts are fixed slices of one public-domain text
  (`gpubench/prompts.py`); prompt *i* is the same bytes for every model, engine and GPU. Tokenizers
  differ: the same text is about 256 / 2,048 / 6,144 tokens for Qwen2.5 and Hermes 3 and about 23 %
  more for Granite. Results report the token counts each server measured.
- **Fixed output length.** `min_tokens = max_tokens = 128`, so every request does the same amount of
  decoding and models that like short answers are not flattered.
- **No cache hits.** No two prompts share a beginning and vLLM's prefix cache is switched off.
- **Same decoding settings for both engines.** Greedy, the model's own sampling defaults ignored
  (Qwen2.5 ships a repetition penalty that would otherwise add work to every step).
- **What the baseline is.** One `generate()` call at a time. Requests that are waiting are padded
  into one batch (dynamic batching; the batch size equals the client's concurrency), and requests
  that arrive while a batch runs wait for it to finish. There is no continuous batching. This is the
  best case for static batching; details in `gpubench/hf_server.py`.
- **The load generator runs on the same instance** as the server, so there is no network latency in
  the numbers.
- **vLLM reserves memory up front** (90 % of the GPU), so its `nvidia-smi` memory reading is the
  reservation, not the need. Peak memory is meaningful for the baseline, where PyTorch's own peak
  allocation is recorded as well.

### Quality check

Speed and cost are the main result; the quality check only guards against comparing a fast model
with a much worse one. 450 four-option questions, 150 per step: ARC-Easy (easy), ARC-Challenge
(medium), MMLU (hard). The model must answer with one letter, greedy decoding, scored against the
answer key the same way for every model (`gpubench/quality.py`, `data/quality/README.md`).

## Limitations

- **One run per instance type.** Each GPU was measured on one instance on one day. The three repeats
  of a cell reuse the same prompts with greedy decoding, so their spread (see `agg_tok_s_std`) shows
  timing jitter inside one run only. It says nothing about differences between instances, days or zones.
- **The cluster cards are not like-for-like with the AWS cards.** The A40, the A100 and the H200
  were measured in batch jobs on shared nodes: the job has one whole GPU and 4 CPU cores, but other
  jobs use the machine's other GPUs, cores, memory bandwidth and file systems at the same time. The
  plan ran in one job on the A40 and was spread over two (A100) and three (H200) jobs; the last
  A100 stage ran on another node than the first three. The driver (595.71.05 against 620.70.06),
  the Python patch release (3.12.14 against 3.12.3), the CPUs and the harness commit differ; between
  the commits the load generator, the prompts, the plan and the server settings are unchanged.
  Repeats agree less well than on AWS, where the largest spread is 2.1 %: it is above 2 % in 7 of 53
  cells on the A40 (largest 11.1 %) and in 5 of 53 on the A100 (largest 9.4 %). On the H200 the vLLM cells stay within 0.7 %; the baseline cells do not (finding 10). One
  H200 stage (Hermes 3) was measured twice: in the first attempt the server stalled for up to 14 s
  with an idle GPU, so that attempt was set aside instead of averaged
  ([results/raw/_disturbed/README.md](results/raw/_disturbed/README.md)). The very first H200 job
  measured nothing at all: another user's server already listened on the port, which the harness
  now detects. Model loading times on the cluster are those of a network file system and say
  nothing about the cards.
- **Prices on the day, one region.** Cost uses the on-demand Linux price in us-east-1 looked up on
  2026-12-02 (`configs/pricing.yaml`). Spot, savings plans and other regions change the cost ranking;
  the throughput numbers do not depend on price.
- **Cost counts the GPU instance at full load.** It assumes the server is kept busy at the stated
  concurrency all the time. Idle time, storage, data transfer and the time to start a server are not in it.
- **Cost is per output token with 128 output tokens per request.** A request with a 6k-token prompt
  mostly pays for reading the prompt. Other output lengths give other costs per output token;
  `total_tok_s_mean` in `cells.csv` counts prompt and output tokens together.
- **Closed-loop load on the same machine.** The client keeps a fixed number of requests in flight and
  runs on the instance's four vCPUs next to the server. Real traffic arrives at random times and over
  a network; time to first token under an arrival-rate load is not measured here.
- **Concurrency stops at 64** (32 for 6k prompts and for the baseline). Where throughput was still
  rising at the last level, the true maximum is higher and the true cost lower than reported.
- **Engines at their defaults.** vLLM ran with its default scheduler settings and 90 % of GPU memory;
  the baseline is one reasonable way to batch `generate()`, not the only one. Neither was tuned per GPU.
  No quantisation, no compilation, bf16 weights only.
- **Three models, one size class, one text.** All prompts are slices of one English public-domain
  text. The quality check is 450 multiple-choice questions; it is a sanity check, not a full evaluation.

## Repository layout

```
gpubench/        client.py (load generator), hf_server.py (Transformers baseline), runner.py (orchestration),
                 gpumon.py (nvidia-smi sampler), quality.py, summarize.py, plots.py, gpus.py (the measured
                 GPUs), stub_server.py (for tests)
configs/         models.yaml (pinned models), pricing.yaml, plan_full.yaml, plan_smoke.yaml, plan_stub.yaml
data/            prompt corpus and the 450-question set, with sources and licences
aws/             launch.sh and bootstrap.sh: run a plan on a self-terminating EC2 instance
cluster/slurm/   setup.sh, job.sbatch, relay.sh: run a plan on a Slurm cluster (see its README.md)
results/         raw/<gpu>/ per-request JSONL and logs, summary/ per-cell CSV; raw/_logs/ run logs,
                 raw/_disturbed/ records kept but not summarised
figures/         regenerated by `python -m gpubench.plots`
scripts/         verify_summary.py (independent recomputation), readme_tables.py (tables of this file)
notes/SPEND.md   what the runs cost
tests/           harness tests that need no GPU
docs/PLAN.md     plan and cost estimate written before the runs
```

## Reproduce

Check the harness on any machine, without a GPU (about 30 seconds):

```bash
uv venv --python 3.12 && uv pip install -e ".[analysis]" && .venv/bin/python -m pytest
```

Run a plan on a machine with an NVIDIA GPU (Linux, Python 3.12, recent driver):

```bash
uv pip install -e ".[gpu]" --torch-backend=auto
python -m gpubench.runner --plan configs/plan_full.yaml --gpu l4 --out results/raw/l4
```

Or on AWS, as the published results were produced. You need a private S3 bucket and an instance
profile that can read and write that bucket only; put their names in `aws/local.env`
(see `aws/local.env.example`).

```bash
aws/launch.sh upload            # pack git HEAD and copy it to the bucket
aws/launch.sh run l4 smoke      # short check on the cheapest GPU
aws/launch.sh run l4 full && aws/launch.sh run a10g full && aws/launch.sh run l40s full
aws/launch.sh status
aws/launch.sh fetch full-YYYYMMDD results/raw
```

Each instance terminates itself when it is done, when a step fails, and after a hard time limit.

Or on a Slurm cluster, as one job or as a chain of short jobs: see
[cluster/slurm/README.md](cluster/slurm/README.md).

Rebuild the tables and figures from the raw records, and check them:

```bash
python -m gpubench.summarize && python -m gpubench.plots
python scripts/verify_summary.py        # recomputes throughput, percentiles and cost without gpubench/summarize.py
python scripts/readme_tables.py --check # the tables in this file are the ones the summary gives
```

## Licences

Code: MIT. Prompt corpus: public-domain text, see `data/corpus/SOURCE.md`. Question set: ARC
(CC BY-SA 4.0) and MMLU (MIT), see `data/quality/README.md`. The models are used under their own
licences (Apache-2.0 for Qwen2.5-7B-Instruct and Granite-3.3-8B-Instruct, the Llama 3 Community
License for Hermes-3-Llama-3.1-8B); no weights are redistributed here.
