# Plan and cost estimate (written 2026-12-02, before any GPU was started)

**Question.** For someone self-hosting a 7B-8B instruct model: which of L4, A10G and L40S is fastest
and cheapest per token, how much does the serving engine matter (vLLM vs plain Transformers), and do
the answers change with the model, the concurrency and the prompt length?

## What runs

| | |
|---|---|
| GPUs | L4 24 GB (`g6.xlarge`, $0.8048/h), A10G 24 GB (`g5.xlarge`, $1.006/h), L40S 48 GB (`g6e.xlarge`, $1.861/h); on-demand, us-east-1, prices from the AWS Price List API on 2026-12-02 |
| Models | Qwen2.5-7B-Instruct (primary), Hermes-3-Llama-3.1-8B, Granite-3.3-8B-Instruct; ungated, pinned revisions (`configs/models.yaml`), bf16 weights |
| Engines | vLLM 0.34.0 OpenAI server (all three models); Transformers 5.22.2 `generate()` with dynamic batching (primary model only) |
| Load | closed loop, concurrency 1 / 4 / 16 / 32 / 64 (baseline up to 32; 6k prompts up to 32) |
| Prompts | ~256, ~2k, ~6k tokens, identical text for every model and GPU; 128 output tokens, greedy |
| Per cell | 1 warm-up round + 3 timed repeats of 8 / 16 / 32 / 64 / 128 requests |
| Quality | 450 multiple-choice questions (ARC-Easy, ARC-Challenge, MMLU; 150 each), every model on every GPU |

One instance per GPU type runs the whole plan (`configs/plan_full.yaml`): four stages, 14 or 12 cells each.

## Order of work

1. Harness tested on the laptop against a model-free stub server and a tiny random model (`pytest`).
2. Smoke run on the cheapest GPU (L4, `configs/plan_smoke.yaml`, about 30 minutes): every model loads,
   both engines answer, an out-of-memory cell is handled, results arrive in S3, the instance terminates.
3. Full plan on the three GPU types in parallel (12 of the account's 16 GPU vCPUs).
4. Fetch, summarise, check the numbers by hand, regenerate figures, write the README.

## Time and cost estimate

Rough single-stream speeds assumed for an 8B model in bf16: L4 about 20 tokens/s, A10G about 35,
L40S about 55; prompt processing about 2k / 4k / 10k tokens/s. Setup (packages, 3 x 16 GB model
downloads, model loads) adds about 25 minutes per instance.

| Run | Instance | Expected time | Expected cost | Hard time limit | Cost at the limit |
|---|---|---|---|---|---|
| Smoke | g6.xlarge | 0.5 h | $0.40 | 75 min | $1.01 |
| Full, L4 | g6.xlarge | 4.0 h | $3.22 | 6.0 h | $4.83 |
| Full, A10G | g5.xlarge | 2.5 h | $2.52 | 4.5 h | $4.53 |
| Full, L40S | g6e.xlarge | 1.75 h | $3.26 | 3.5 h | $6.51 |
| Disks (150 GB gp3, 6000 IOPS, 500 MB/s) and S3 | | | $0.40 | | $0.60 |
| **Total** | | | **about $9.80** | | **$17.48** |

Budget: $30 including failed attempts. Even if every instance ran into its hard time limit, the total
stays under the budget, with about $12 left for one repeated stage. The running tally is in
`notes/SPEND.md`.

## Safety

Every instance powers itself off (and thereby terminates) when the plan finishes, when a step fails,
and after its hard time limit, which is set as the very first command. Instances have no key pair, no
inbound access and no credentials; they can only read and write one private S3 bucket through an
instance profile. `aws/launch.sh` refuses to start anything when the account's GPU vCPU quota has no
room left or when the benchmark would exceed 12 vCPUs. (Changed on 2026-12-03: the first version
refused to start while other tagged work was running in the account.)
