# gpu-inference-bench

<a href="https://ddaniel-code.github.io/Gpu-inference-bench/"><img src="docs/assets/token-race.svg" width="880"
alt="Animation: the same language model on six GPUs. The bars show how many tokens each card writes per second, first with one user, then with 64 users at the same time."></a>

**The same language model on six GPUs, timed request by request: which card and which serving
engine give the most speed for the money.**

**New to GPUs? Start with the [interactive explanation](https://ddaniel-code.github.io/Gpu-inference-bench/).** It is built only from the
numbers measured in this repository. Everything behind this page is in the
[technical report](docs/REPORT.md).

- **Use vLLM.** It is 1.1 to 3.0 times faster than the plain Hugging Face Transformers baseline
  on the three AWS cards.
- **The order of the cards never changes.** L40S, then A10G, then L4, in all 42 vLLM cells.
- **Sharing a card is what makes a token cheap.** One short request at a time costs $9.29 to
  $12.72 per million output tokens; 64 at a time cost $0.29 to $0.36.
- **For long prompts, memory decides.** For 2k and 6k-token prompts under load the L40S is 33 to
  38 % cheaper than either 24 GB card, and the only one that keeps the wait for the first token
  in seconds.
- **The card does not change the answers.** Per model, the number of right answers differs by at
  most 2 of 450 between the three AWS cards.

![How the benchmark runs: a launcher starts the plan runner on one GPU node; the load generator sends the same prompts to a vLLM server and to a Transformers baseline; every request becomes one line in the raw records, from which the summaries and the explainer site are built](docs/assets/architecture-overview.svg)

Six cards: L4, A10G and L40S on AWS; A40, A100 and H200 on a shared research cluster, measured
the same way. The full drawing, with the fault drill and the alert rules, is in the
[report](docs/REPORT.md#system-architecture).

## What is inside

| Part | How far it is | Read more |
|---|---|---|
| **Serving** | Measured on six cards: speed, waiting time and cost per token | [report](docs/REPORT.md#findings) · [page](https://ddaniel-code.github.io/Gpu-inference-bench/) |
| **Watching and breaking a server** | Written and tested against a stand-in server; run once on a real server on one GPU | [records](results/reliability/README.md#a40-one-run-on-a-real-server) · [watching](https://ddaniel-code.github.io/Gpu-inference-bench/watch.html) · [breaking](https://ddaniel-code.github.io/Gpu-inference-bench/drills.html) |
| **Capacity** | The most requests a second a card takes before it breaks a promise about waiting time, for two cards | [records](results/capacity/README.md) · [page](https://ddaniel-code.github.io/Gpu-inference-bench/capacity.html) |
| **Fine-tuning** | What a training step costs in time and memory, on three cards, one run each | [records](results/raw_finetune/README.md) · [page](https://ddaniel-code.github.io/Gpu-inference-bench/tune.html) |
| **Compression** | The same model with 8-bit and 4-bit weights against 16 bit, on two cards | [records](results/raw_compress/README.md) · [page](https://ddaniel-code.github.io/Gpu-inference-bench/compress.html) |
| **Model size** | The same family from 0.5 to 32 billion parameters, one run per card | [records](results/raw_size/README.md) · [page](https://ddaniel-code.github.io/Gpu-inference-bench/size.html) |

What comes next, and how far each part really is: [docs/ROADMAP.md](docs/ROADMAP.md).

## Try it

Check the harness on any machine, without a GPU (about 30 seconds):

```bash
uv venv --python 3.12 && uv pip install -e ".[analysis]" && .venv/bin/python -m pytest
```

Running a plan on a GPU, on AWS or on a Slurm cluster: [Reproduce](docs/REPORT.md#reproduce).

## Read more

| Read | For |
|---|---|
| [Findings](docs/REPORT.md#findings) | the nine findings, with the numbers behind each |
| [Result tables](docs/REPORT.md#result-tables) | every cell: speed, waiting time, cost |
| [What is measured](docs/REPORT.md#what-is-measured) | the metrics, the design decisions, the quality check |
| [Limitations](docs/REPORT.md#limitations) | what these numbers do not show |
| [Repository layout](docs/REPORT.md#repository-layout) | where each piece of code and data lives |
| [Roadmap](docs/ROADMAP.md) | the order of the work and the state of each step |

## Licences

See [Licences](docs/REPORT.md#licences) in the report.
