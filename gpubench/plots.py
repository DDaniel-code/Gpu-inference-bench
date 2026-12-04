"""Regenerate every figure from the summary tables.

    python -m gpubench.summarize && python -m gpubench.plots

Reads results/summary/{cells,best,quality}.csv and writes figures/*.png. Colour always means the GPU
(gpubench/gpus.py); line style means the engine or the percentile; marker shape means the model.
Identity is never carried by colour alone.

The cost analysis needs an hourly price, so every figure except the last shows the GPUs that have one
(configs/pricing.yaml). `speed_all_gpus.png` puts all measured GPUs side by side, priced or not.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

from . import gpus as gpu_table  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRIMARY = "qwen2.5-7b"
GPUS, GPU_NAME, GPU_SHORT, GPU_COLOR = list(gpu_table.GPUS), gpu_table.NAME, gpu_table.SHORT, gpu_table.COLOR
MODELS = ["qwen2.5-7b", "hermes3-llama3.1-8b", "granite3.3-8b"]
MODEL_NAME = {"qwen2.5-7b": "Qwen2.5-7B", "hermes3-llama3.1-8b": "Hermes-3 (Llama-3.1-8B)",
              "granite3.3-8b": "Granite-3.3-8B"}
MODEL_MARKER = {"qwen2.5-7b": "o", "hermes3-llama3.1-8b": "s", "granite3.3-8b": "^"}
PROMPTS = ["short", "medium", "long"]
PROMPT_NAME = {"short": "256-token prompt", "medium": "2k-token prompt", "long": "6k-token prompt"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 7,
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 170,
    "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.5,
})


def conc_axis(ax, values) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(values))
    ax.set_xticklabels([str(int(v)) for v in sorted(values)])
    ax.minorticks_off()


def place_labels(ax, labels, side: bool = True, gap: float = 10.5) -> None:
    """Write value labels at their points so that labels sharing an x position never overlap.

    labels: (x, y, text). side=True puts them to the right of the points, pushed apart vertically;
    side=False puts them above the points, except the lowest of a group, which goes below.
    Call after the axis limits and the layout are final."""
    groups: dict[float, list] = {}
    for x, y, text in labels:
        px = ax.transData.transform((x, y))
        groups.setdefault(round(px[0] / 4), []).append((px[1], x, y, text))
    to_points = 72 / ax.figure.dpi
    for group in groups.values():
        group.sort()
        last = None
        for i, (py, x, y, text) in enumerate(group):
            if not side and i == 0 and len(group) > 1:
                ax.annotate(text, (x, y), xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                            fontsize=8.5, color=INK)
                continue
            target = py if last is None else max(py, last + gap / to_points)
            last = target
            shift = (target - py) * to_points
            ax.annotate(text, (x, y), xytext=(6, shift) if side else (0, 6 + shift), textcoords="offset points",
                        ha="left" if side else "center", va="center" if side else "bottom", fontsize=8.5, color=INK)


def seconds_axis(ax) -> None:
    """Log axis for durations with plain 1-2-5 tick labels instead of powers of ten."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def gpu_handles(gpus) -> list[Line2D]:
    return [Line2D([], [], color=GPU_COLOR[g], marker="o", label=GPU_NAME[g]) for g in gpus]


def finish(fig, path: Path, title: str, subtitle: str, handles=None, ncol: int = 3) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, wrap=True)
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def sel(cells: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(cells), dtype=bool)
    for k, v in kw.items():
        m &= (cells[k] == v).to_numpy()
    return cells[m].sort_values("concurrency")


def fig_throughput(cells: pd.DataFrame, out: Path) -> None:
    """Aggregate output tokens/s against concurrency: one panel per prompt length, vLLM and the baseline."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), sharey=False)
    labels: dict = {}
    for ax, prompt in zip(axes, PROMPTS):
        for g in gpus:
            for engine, ls, mk in (("vllm", "-", "o"), ("hf", "--", "s")):
                d = sel(cells, gpu=g, model=PRIMARY, engine=engine, prompt=prompt)
                d = d[d["agg_tok_s_mean"].notna()]
                if not len(d):
                    continue
                err = [d["agg_tok_s_mean"] - d["agg_tok_s_min"], d["agg_tok_s_max"] - d["agg_tok_s_mean"]]
                ax.errorbar(d["concurrency"], d["agg_tok_s_mean"], yerr=err, color=GPU_COLOR[g], ls=ls, marker=mk,
                            capsize=2.5, elinewidth=1)
                if engine == "vllm":
                    last = d.iloc[-1]
                    labels.setdefault(ax, []).append((last["concurrency"], last["agg_tok_s_mean"],
                                                      f"{last['agg_tok_s_mean']:,.0f}"))
        conc_axis(ax, sorted(set(sel(cells, model=PRIMARY, prompt=prompt)["concurrency"])))
        ax.set_title(PROMPT_NAME[prompt])
        ax.set_xlabel("concurrent requests")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.12)
    axes[0].set_ylabel("output tokens / s (all requests together)")
    handles = gpu_handles(gpus) + [Line2D([], [], color=INK2, ls="-", marker="o", label="vLLM"),
                                   Line2D([], [], color=INK2, ls="--", marker="s", label="Transformers baseline")]
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    for ax, items in labels.items():
        place_labels(ax, items)
    finish(fig, out / "throughput_vs_concurrency.png", "Throughput against concurrency",
           f"{MODEL_NAME[PRIMARY]}, 128 output tokens per request. Points are the mean of three repeats, bars the "
           "range. A missing baseline point means that cell ran out of GPU memory.", handles, ncol=5)


def fig_latency(cells: pd.DataFrame, out: Path) -> None:
    """Time to first token and end-to-end latency (median and p95) against concurrency, vLLM."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex="col")
    for row, (metric, label) in enumerate((("ttft", "time to first token (s)"), ("e2e", "end-to-end latency (s)"))):
        for col, prompt in enumerate(PROMPTS):
            ax = axes[row, col]
            for g in gpus:
                d = sel(cells, gpu=g, model=PRIMARY, engine="vllm", prompt=prompt)
                d = d[d[f"{metric}_p50_s"].notna()]
                if not len(d):
                    continue
                ax.plot(d["concurrency"], d[f"{metric}_p50_s"], color=GPU_COLOR[g], marker="o")
                ax.plot(d["concurrency"], d[f"{metric}_p95_s"], color=GPU_COLOR[g], marker="v", ls=":")
            seconds_axis(ax)
            conc_axis(ax, sorted(set(sel(cells, model=PRIMARY, engine="vllm", prompt=prompt)["concurrency"])))
            if row == 0:
                ax.set_title(PROMPT_NAME[prompt])
            else:
                ax.set_xlabel("concurrent requests")
            if col == 0:
                ax.set_ylabel(label)
    handles = gpu_handles(gpus) + [Line2D([], [], color=INK2, marker="o", label="median"),
                                   Line2D([], [], color=INK2, marker="v", ls=":", label="95th percentile")]
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    finish(fig, out / "latency_vs_concurrency.png", "Latency against concurrency (vLLM)",
           f"{MODEL_NAME[PRIMARY]}, 128 output tokens per request, log scale. Percentiles pool all requests of the "
           "three repeats.", handles, ncol=5)


def fig_prompt_length(cells: pd.DataFrame, out: Path) -> None:
    """Throughput against the measured prompt length at a low and a high concurrency."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    levels = [c for c in (1, 16) if c in set(cells["concurrency"])]
    fig, axes = plt.subplots(1, len(levels), figsize=(5.2 * len(levels), 4.8), squeeze=False)
    labels: dict = {}
    for ax, conc in zip(axes[0], levels):
        top = 0.0
        for g in gpus:
            d = cells[(cells["gpu"] == g) & (cells["model"] == PRIMARY) & (cells["engine"] == "vllm")
                      & (cells["concurrency"] == conc) & cells["agg_tok_s_mean"].notna()].sort_values("prompt_tokens_mean")
            if not len(d):
                continue
            ax.plot(d["prompt_tokens_mean"], d["agg_tok_s_mean"], color=GPU_COLOR[g], marker="o")
            top = max(top, d["agg_tok_s_mean"].max())
            labels.setdefault(ax, []).extend((r.prompt_tokens_mean, r.agg_tok_s_mean, f"{r.agg_tok_s_mean:,.0f}")
                                             for r in d.itertuples())
        ax.set_xscale("log")
        ticks = sorted(cells[(cells["model"] == PRIMARY) & (cells["engine"] == "vllm")]
                       .groupby("prompt")["prompt_tokens_mean"].mean().dropna())
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,.0f}" for t in ticks])
        ax.minorticks_off()
        ax.margins(x=0.1)
        ax.set_ylim(0, top * 1.18 if top else 1)
        ax.set_title(f"{conc} concurrent request{'s' if conc > 1 else ''}")
        ax.set_xlabel("prompt tokens (measured mean)")
    axes[0][0].set_ylabel("output tokens / s")
    fig.tight_layout(rect=(0, 0.08, 1, 0.88))
    for ax, items in labels.items():
        place_labels(ax, items, side=False)
    finish(fig, out / "throughput_vs_prompt_length.png", "Throughput against prompt length (vLLM)",
           f"{MODEL_NAME[PRIMARY]}, 128 output tokens per request. Longer prompts spend more of each request on "
           "reading the prompt.", gpu_handles(gpus))


def fig_cost(best: pd.DataFrame, out: Path) -> None:
    """Cost per million output tokens at each GPU's best concurrency, by model and prompt length."""
    best = best[best["engine"] == "vllm"]
    gpus = [g for g in GPUS if g in set(best["gpu"])]
    models = [m for m in MODELS if m in set(best["model"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    width = 0.24
    for ax, prompt in zip(axes, PROMPTS):
        for i, g in enumerate(gpus):
            for j, m in enumerate(models):
                d = best[(best["gpu"] == g) & (best["model"] == m) & (best["prompt"] == prompt)]
                if not len(d) or pd.isna(d.iloc[0].get("usd_per_m_output_tokens")):
                    continue
                r = d.iloc[0]
                x = j + (i - (len(gpus) - 1) / 2) * (width + 0.03)
                ax.bar(x, r["usd_per_m_output_tokens"], width=width, color=GPU_COLOR[g],
                       yerr=r.get("usd_per_m_output_tokens_std"), error_kw={"elinewidth": 1, "ecolor": INK2})
                ax.annotate(f"${r['usd_per_m_output_tokens']:.2f}\nc={int(r['concurrency'])}",
                            (x, r["usd_per_m_output_tokens"]), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_NAME[m].replace(" (", "\n(") for m in models], fontsize=8.5)
        ax.set_title(PROMPT_NAME[prompt])
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.22)
    axes[0].set_ylabel("USD per million output tokens")
    handles = [plt.Rectangle((0, 0), 1, 1, color=GPU_COLOR[g], label=GPU_NAME[g]) for g in gpus]
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    finish(fig, out / "cost_per_million_tokens.png", "Cost per million output tokens at the best concurrency (vLLM)",
           "On-demand us-east-1 price divided by the highest measured throughput; c is the concurrency that reached "
           "it. 128 output tokens per request, so long prompts cost more per output token.", handles)


def fig_engines(cells: pd.DataFrame, out: Path) -> None:
    """How many times faster vLLM is than the Transformers baseline, per cell."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True)
    labels: dict = {}
    for ax, prompt in zip(axes, PROMPTS):
        for i, g in enumerate(gpus):
            v = sel(cells, gpu=g, model=PRIMARY, engine="vllm", prompt=prompt).set_index("concurrency")
            h = sel(cells, gpu=g, model=PRIMARY, engine="hf", prompt=prompt).set_index("concurrency")
            both = v[["agg_tok_s_mean"]].merge(h[["agg_tok_s_mean"]], left_index=True, right_index=True, suffixes=("_v", "_h"))
            ratio = (both["agg_tok_s_mean_v"] / both["agg_tok_s_mean_h"]).dropna()
            if len(ratio):
                ax.plot(ratio.index, ratio.values, color=GPU_COLOR[g], marker="o")
                labels.setdefault(ax, []).append((ratio.index[-1], ratio.iloc[-1], f"{ratio.iloc[-1]:.1f}x"))
            # Cells where the baseline has no result: one row of crosses per GPU along the bottom edge.
            failed = both[both["agg_tok_s_mean_h"].isna()].index
            ax.plot(failed, [0.05 + 0.07 * i] * len(failed), color=GPU_COLOR[g], marker="x", ls="none", markersize=8,
                    markeredgecolor=GPU_COLOR[g], markeredgewidth=2, transform=ax.get_xaxis_transform())
        ax.axhline(1, color=INK2, lw=1)
        conc_axis(ax, sorted(set(sel(cells, model=PRIMARY, engine="hf", prompt=prompt)["concurrency"])) or [1])
        ax.set_title(PROMPT_NAME[prompt])
        ax.set_xlabel("concurrent requests")
        ax.margins(x=0.12)
    axes[0].set_ylabel("vLLM throughput / baseline throughput")
    handles = gpu_handles(gpus) + [Line2D([], [], color=INK2, marker="x", ls="none", markeredgecolor=INK2,
                                          markeredgewidth=2, label="baseline ran out of memory")]
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    for ax, items in labels.items():
        place_labels(ax, items)
    finish(fig, out / "vllm_vs_transformers.png", "vLLM against the Transformers baseline",
           f"{MODEL_NAME[PRIMARY]}. Ratio of aggregate output tokens/s in the same cell; the baseline batches all "
           "concurrent requests into one generate() call.", handles, ncol=4)


def fig_models(cells: pd.DataFrame, out: Path) -> None:
    """Throughput against concurrency for every model (vLLM), one panel per prompt length."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    models = [m for m in MODELS if m in set(cells["model"])]
    fig, axes = plt.subplots(1, len(PROMPTS), figsize=(13, 4.9))
    styles = {m: s for m, s in zip(MODELS, ("-", "--", ":"))}
    for ax, prompt in zip(axes, PROMPTS):
        for g in gpus:
            for m in models:
                d = sel(cells, gpu=g, model=m, engine="vllm", prompt=prompt)
                d = d[d["agg_tok_s_mean"].notna()]
                if len(d):
                    ax.plot(d["concurrency"], d["agg_tok_s_mean"], color=GPU_COLOR[g], ls=styles[m],
                            marker=MODEL_MARKER[m])
        conc_axis(ax, sorted(set(sel(cells, engine="vllm", prompt=prompt)["concurrency"])) or [1])
        ax.set_title(PROMPT_NAME[prompt])
        ax.set_xlabel("concurrent requests")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("output tokens / s (all requests together)")
    handles = gpu_handles(gpus) + [Line2D([], [], color=INK2, ls=styles[m], marker=MODEL_MARKER[m],
                                          label=MODEL_NAME[m]) for m in models]
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    words = {1: "One", 2: "Two", 3: "Three"}
    title = (f"{words.get(len(models), len(models))} model{'s' if len(models) != 1 else ''} on "
             f"{words.get(len(gpus), len(gpus)).lower()} GPU{'s' if len(gpus) != 1 else ''} (vLLM)")
    finish(fig, out / "models_throughput.png", title,
           "Same prompts for every model. Granite's tokenizer turns the same text into about 23 % more tokens, and "
           "models with a larger key/value cache per token fit fewer long prompts into 24 GB.", handles, ncol=3)


def fig_quality(quality: pd.DataFrame, best: pd.DataFrame, out: Path, prompt: str = "medium") -> None:
    """Accuracy against cost and against throughput (one point per model and GPU), plus the difficulty ladder."""
    if not len(quality):
        return
    q = quality[quality["engine"] == "vllm"]
    b = best[(best["engine"] == "vllm") & (best["prompt"] == prompt)]
    d = q.merge(b, on=["gpu", "model"], how="inner")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    for ax, (col, label, logx) in zip(axes[:2], (("usd_per_m_output_tokens", "USD per million output tokens", False),
                                                 ("agg_tok_s_mean", "output tokens / s at best concurrency", False))):
        for r in d.itertuples():
            ax.errorbar(getattr(r, col), 100 * r.accuracy, yerr=[[100 * (r.accuracy - r.ci95_low)],
                        [100 * (r.ci95_high - r.accuracy)]], color=GPU_COLOR[r.gpu], marker=MODEL_MARKER[r.model],
                        markersize=9, capsize=2.5, elinewidth=1, ls="none")
        ax.set_xlabel(label)
        ax.set_xlim(left=0)
        ax.margins(x=0.1)
    axes[0].set_ylabel("accuracy on 450 questions (%)")
    axes[0].set_title("Accuracy against cost")
    axes[1].set_title("Accuracy against throughput")
    ax = axes[2]
    tiers = ["easy", "medium", "hard"]
    per_model = q.groupby("model")[[f"accuracy_{t}" for t in tiers]].mean()
    for m in [m for m in MODELS if m in per_model.index]:
        vals = 100 * per_model.loc[m].to_numpy()
        ax.plot(range(3), vals, color=INK2, marker=MODEL_MARKER[m], ls={"o": "-", "s": "--", "^": ":"}[MODEL_MARKER[m]])
        ax.annotate(f"{vals[-1]:.0f}", (2, vals[-1]), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=8.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["easy\nARC-Easy", "medium\nARC-Challenge", "hard\nMMLU"])
    ax.set_title("Difficulty ladder (150 questions per step)")
    ax.margins(x=0.15)
    ax.axhline(25, color=GRID, lw=1.5)
    ax.annotate("chance", (0, 25), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
    models = [m for m in MODELS if m in set(q["model"])]
    gpus = [g for g in GPUS if g in set(d["gpu"])]
    handles = ([Line2D([], [], color=GPU_COLOR[g], marker="o", ls="none", label=GPU_NAME[g]) for g in gpus]
               + [Line2D([], [], color=INK2, marker=MODEL_MARKER[m], ls="none", label=MODEL_NAME[m]) for m in models])
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    finish(fig, out / "accuracy_vs_cost.png", "Answer quality against cost and speed",
           f"Cost and throughput: best vLLM cell with {PROMPT_NAME[prompt]}s. Bars are 95 % Wilson intervals; "
           "differences smaller than the bars are not established.", handles, ncol=3)


def fig_all_gpus(cells: pd.DataFrame, priced: set[str], out: Path) -> None:
    """Every measured GPU side by side: throughput and 95th-percentile time to first token (vLLM)."""
    gpus = [g for g in GPUS if g in set(cells["gpu"])]
    marker = {g: "o" if g in priced else "D" for g in gpus}
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.0), sharex="col")
    labels: dict = {}
    for col, prompt in enumerate(PROMPTS):
        top, low = axes[0, col], axes[1, col]
        for g in gpus:
            d = sel(cells, gpu=g, model=PRIMARY, engine="vllm", prompt=prompt)
            d = d[d["agg_tok_s_mean"].notna()]
            if not len(d):
                continue
            top.plot(d["concurrency"], d["agg_tok_s_mean"], color=GPU_COLOR[g], marker=marker[g])
            low.plot(d["concurrency"], d["ttft_p95_s"], color=GPU_COLOR[g], marker=marker[g])
            last = d.iloc[-1]
            labels.setdefault(top, []).append((last["concurrency"], last["agg_tok_s_mean"],
                                               f"{GPU_SHORT[g]} {last['agg_tok_s_mean']:,.0f}"))
        levels = sorted(set(sel(cells, model=PRIMARY, engine="vllm", prompt=prompt)["concurrency"])) or [1]
        conc_axis(top, levels)
        conc_axis(low, levels)
        top.set_ylim(bottom=0)
        top.set_xlim(levels[0] / 1.3, levels[-1] * 3.4)       # room on the right for the line labels
        top.set_title(PROMPT_NAME[prompt])
        seconds_axis(low)
        low.axhline(2, color=INK2, lw=1, ls=(0, (4, 3)))
        low.set_xlabel("concurrent requests")
    axes[0, 0].set_ylabel("output tokens / s (all requests together)")
    axes[1, 0].set_ylabel("time to first token, 95th percentile (s)")
    axes[1, 0].annotate("2 s", (1, 2), xytext=(2, 3), textcoords="offset points", fontsize=8, color=INK2)
    handles = [Line2D([], [], color=GPU_COLOR[g], marker=marker[g], label=GPU_NAME[g]) for g in gpus]
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    for ax, items in labels.items():
        place_labels(ax, items)
    finish(fig, out / "speed_all_gpus.png", "All measured GPUs: throughput and time to first token (vLLM)",
           f"{MODEL_NAME[PRIMARY]}, 128 output tokens per request. Circles: rented cloud instances. Diamonds: cards "
           "of a shared cluster, measured in batch jobs on shared nodes, without a price.", handles,
           ncol=min(len(gpus), 6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results" / "summary"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    summary, out = Path(args.summary), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(summary / "cells.csv")
    best = pd.read_csv(summary / "best.csv")
    quality = pd.read_csv(summary / "quality.csv") if (summary / "quality.csv").stat().st_size > 5 else pd.DataFrame()
    priced = gpu_table.priced()
    every = cells
    if set(cells["gpu"]) - priced:
        fig_all_gpus(every, priced, out)
    cells, best = cells[cells["gpu"].isin(priced)], best[best["gpu"].isin(priced)]
    if len(quality):
        quality = quality[quality["gpu"].isin(priced)]
    fig_throughput(cells, out)
    fig_latency(cells, out)
    fig_prompt_length(cells, out)
    fig_cost(best, out)
    fig_engines(cells, out)
    fig_models(cells, out)
    fig_quality(quality, best, out)


if __name__ == "__main__":
    main()
