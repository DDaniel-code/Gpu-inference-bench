# gpu-inference-bench

A small, reproducible benchmark of self-hosted 7B-8B instruct models on three AWS GPUs.

**Question.** If you serve a 7B-8B instruct model yourself, which of NVIDIA L4, A10G and L40S gives
the best speed and the lowest cost per token, how much does the serving engine matter (vLLM against
plain Hugging Face Transformers), and do the answers change with the model, the concurrency and the
prompt length?

> **Status: the harness is finished and tested; the GPU runs have not been done yet.** This file
> describes the method. Results, figures and findings are added after the runs (see `docs/PLAN.md`).

## What is measured

| | |
|---|---|
| GPUs | L4 24 GB (`g6.xlarge`), A10G 24 GB (`g5.xlarge`), L40S 48 GB (`g6e.xlarge`); one GPU, 4 vCPUs each; AWS us-east-1, on-demand |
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
  differ: the same text is about 256 / 2,048 / 6,144 tokens for Qwen2.5 and Hermes 3 and about 25 %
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

## Repository layout

```
gpubench/        client.py (load generator), hf_server.py (Transformers baseline), runner.py (orchestration),
                 gpumon.py (nvidia-smi sampler), quality.py, summarize.py, plots.py, stub_server.py (for tests)
configs/         models.yaml (pinned models), pricing.yaml, plan_full.yaml, plan_smoke.yaml, plan_stub.yaml
data/            prompt corpus and the 450-question set, with sources and licences
aws/             launch.sh and bootstrap.sh: run a plan on a self-terminating EC2 instance
results/         raw/ per-request JSONL, summary/ per-cell CSV      (added after the runs)
figures/         regenerated by `python -m gpubench.plots`          (added after the runs)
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

Rebuild the tables and figures from the raw records:

```bash
python -m gpubench.summarize && python -m gpubench.plots
```

## Licences

Code: MIT. Prompt corpus: public-domain text, see `data/corpus/SOURCE.md`. Question set: ARC
(CC BY-SA 4.0) and MMLU (MIT), see `data/quality/README.md`. The models are used under their own
licences (Apache-2.0 for Qwen2.5-7B-Instruct and Granite-3.3-8B-Instruct, the Llama 3 Community
License for Hermes-3-Llama-3.1-8B); no weights are redistributed here.
