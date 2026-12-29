"""Write the result tables of docs/REPORT.md from results/summary/*.csv.

    python scripts/readme_tables.py           rewrite the block between the two markers in docs/REPORT.md
    python scripts/readme_tables.py --check   exit non-zero if docs/REPORT.md is not up to date

The tables in the report are never typed by hand: they are whatever this script prints for the
committed summary files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gpubench.gpus import SHORT as GPU_NAME  # noqa: E402

BEGIN, END = "<!-- tables:begin (scripts/readme_tables.py) -->", "<!-- tables:end -->"
MODEL_NAME = {"qwen2.5-7b": "Qwen2.5-7B", "hermes3-llama3.1-8b": "Hermes-3 (Llama-3.1-8B)",
              "granite3.3-8b": "Granite-3.3-8B"}
PROMPT_NAME = {"short": "256", "medium": "2k", "long": "6k"}
PRIMARY = "qwen2.5-7b"


def num(x: float, digits: int = 3) -> str:
    """Three significant digits, without scientific notation."""
    if pd.isna(x):
        return "–"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{max(0, digits - 1 - int(f'{abs(x):e}'.split('e')[1]))}f}"


def usd(x: float) -> str:
    """A cost, or a dash for a GPU without an hourly price."""
    return "–" if pd.isna(x) else "$" + num(x)


def text(x) -> str:
    return "–" if pd.isna(x) else str(x)


def table(header: list[str], rows: list[list[str]], right: int = 1) -> str:
    """Markdown table; columns from index `right` on are right-aligned."""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i < right else "---:" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def order(values, names: dict) -> list:
    present = set(values)
    return [k for k in names if k in present]


def best_cells(cells: pd.DataFrame, **where) -> pd.DataFrame:
    d = cells[cells["agg_tok_s_mean"].notna()]
    for k, v in where.items():
        d = d[d[k] == v]
    return d.loc[d.groupby(["gpu", "model", "prompt"], sort=False)["agg_tok_s_mean"].idxmax()]


def t_best(cells: pd.DataFrame) -> str:
    b = best_cells(cells, engine="vllm", model=PRIMARY)
    rows = []
    for p in PROMPT_NAME:
        for g in order(b["gpu"], GPU_NAME):
            r = b[(b["prompt"] == p) & (b["gpu"] == g)].iloc[0]
            rows.append([PROMPT_NAME[p], GPU_NAME[g], str(r["concurrency"]), num(r["agg_tok_s_mean"]),
                         usd(r["usd_per_m_output_tokens"]),
                         f"{num(r['ttft_p50_s'])} / {num(r['ttft_p95_s'])}",
                         f"{num(r['e2e_p50_s'])} / {num(r['e2e_p95_s'])}"])
    return table(["Prompt tokens", "GPU", "Best concurrency", "Output tokens/s", "USD per 1M output tokens",
                  "TTFT p50 / p95 (s)", "End-to-end p50 / p95 (s)"], rows, right=2)


def t_bounded(cells: pd.DataFrame, limit: float = 2.0) -> str:
    d = cells[(cells["engine"] == "vllm") & (cells["model"] == PRIMARY) & cells["agg_tok_s_mean"].notna()
              & (cells["ttft_p95_s"] <= limit)]
    b = d.loc[d.groupby(["gpu", "prompt"], sort=False)["agg_tok_s_mean"].idxmax()]
    rows = []
    for p in PROMPT_NAME:
        for g in order(cells["gpu"], GPU_NAME):
            r = b[(b["prompt"] == p) & (b["gpu"] == g)]
            if not len(r):
                rows.append([PROMPT_NAME[p], GPU_NAME[g], "none", "–", "–", "–"])
                continue
            r = r.iloc[0]
            rows.append([PROMPT_NAME[p], GPU_NAME[g], str(r["concurrency"]), num(r["agg_tok_s_mean"]),
                         usd(r["usd_per_m_output_tokens"]), num(r["ttft_p95_s"])])
    return table(["Prompt tokens", "GPU", "Concurrency",
                  "Output tokens/s", "USD per 1M output tokens", "TTFT p95 (s)"], rows, right=2)


def t_engines(cells: pd.DataFrame) -> str:
    d = cells[cells["model"] == PRIMARY]
    gpus = order(d["gpu"], GPU_NAME)
    header = ["Prompt tokens", "Concurrency"] + [f"{GPU_NAME[g]}: Transformers / vLLM / ratio" for g in gpus]
    rows = []
    hf = d[d["engine"] == "hf"]
    for p in PROMPT_NAME:
        for c in sorted(set(hf[hf["prompt"] == p]["concurrency"])):
            row = [PROMPT_NAME[p], str(c)]
            for g in gpus:
                h = hf[(hf["gpu"] == g) & (hf["prompt"] == p) & (hf["concurrency"] == c)]
                v = d[(d["engine"] == "vllm") & (d["gpu"] == g) & (d["prompt"] == p) & (d["concurrency"] == c)]
                vt = v["agg_tok_s_mean"].iloc[0] if len(v) else float("nan")
                if not len(h):
                    row.append(f"– / {num(vt)} / –")
                elif pd.isna(h["agg_tok_s_mean"].iloc[0]):
                    row.append(f"out of memory / {num(vt)} / –")
                else:
                    ht = h["agg_tok_s_mean"].iloc[0]
                    row.append(f"{num(ht)} / {num(vt)} / {vt / ht:.2f}x")
            rows.append(row)
    return table(header, rows, right=2)


def t_models(cells: pd.DataFrame, quality: pd.DataFrame, stages: pd.DataFrame) -> str:
    b = best_cells(cells, engine="vllm")
    rows = []
    for m in order(b["model"], MODEL_NAME):
        for g in order(b["gpu"], GPU_NAME):
            r = b[(b["model"] == m) & (b["gpu"] == g)].set_index("prompt")
            q = quality[(quality["model"] == m) & (quality["gpu"] == g)]
            s = stages[(stages["model"] == m) & (stages["gpu"] == g) & (stages["engine"] == "vllm")]
            kv = s["kv_cache_tokens"].iloc[0] if len(s) and "kv_cache_tokens" in s else float("nan")
            rows.append([MODEL_NAME[m], GPU_NAME[g]]
                        + [(f"{num(r.loc[p, 'agg_tok_s_mean'])} ({usd(r.loc[p, 'usd_per_m_output_tokens'])})"
                            if pd.notna(r.loc[p, "usd_per_m_output_tokens"]) else num(r.loc[p, "agg_tok_s_mean"]))
                           if p in r.index else "–" for p in PROMPT_NAME]
                        + ["–" if pd.isna(kv) else f"{int(kv):,}",
                           f"{q['accuracy'].iloc[0] * 100:.1f} %" if len(q) else "–"])
    return table(["Model", "GPU"] + [f"{PROMPT_NAME[p]}-token prompts: tokens/s (USD per 1M)" for p in PROMPT_NAME]
                 + ["Key/value cache (tokens)", "Accuracy"], rows, right=2)


def t_quality(quality: pd.DataFrame) -> str:
    rows = []
    for m in order(quality["model"], MODEL_NAME):
        for g in order(quality["gpu"], GPU_NAME):
            q = quality[(quality["model"] == m) & (quality["gpu"] == g)]
            if not len(q):
                continue
            q = q.iloc[0]
            rows.append([MODEL_NAME[m], GPU_NAME[g], f"{int(q['correct'])} / {int(q['n'])}",
                         f"{q['accuracy'] * 100:.1f} %", f"{q['ci95_low'] * 100:.1f} – {q['ci95_high'] * 100:.1f} %",
                         *(f"{q[f'accuracy_{t}'] * 100:.1f} %" for t in ("easy", "medium", "hard")),
                         str(int(q["invalid"]))])
    return table(["Model", "GPU", "Correct", "Accuracy", "95 % interval", "Easy (ARC-Easy)", "Medium (ARC-Challenge)",
                  "Hard (MMLU)", "Unparsable answers"], rows, right=2)


def t_env(env: pd.DataFrame, stages: pd.DataFrame) -> str:
    rows = []
    for g in order(env["gpu"], GPU_NAME):
        e = env[env["gpu"] == g].iloc[0]
        status = stages[stages["gpu"] == g]["status"]
        done = f"{int((status == 'ok').sum())} of {int(e['stages_planned'])}"
        if (status != "ok").any():
            done += f" ({int((status != 'ok').sum())} failed)"
        cloud = pd.notna(e["instance_type"])
        where = f"`{e['instance_type']}`, {e['availability_zone']}" if cloud else text(e.get("site"))
        jobs = "1" if cloud else text(e.get("jobs") if pd.isna(e.get("jobs")) else int(e["jobs"]))
        rows.append([GPU_NAME[g], where, str(e["gpu_name"]), f"{int(e['gpu_memory_mib']):,} MiB",
                     str(e["driver"]), str(e["started_utc"])[:16].replace("T", " "),
                     str(e["finished_utc"])[:16].replace("T", " "), jobs, done])
    return table(["GPU", "Where", "Reported name", "Memory", "Driver", "Started (UTC)", "Finished (UTC)",
                  "Jobs", "Stages measured"], rows, right=9)


def build(s: Path = ROOT / "results" / "summary") -> str:
    cells, quality = pd.read_csv(s / "cells.csv"), pd.read_csv(s / "quality.csv")
    stages, env = pd.read_csv(s / "stages.csv"), pd.read_csv(s / "env.csv")
    parts = [
        "**Runs.** One instance per GPU type ran the whole plan once."
        + (" The cluster cards ran the same plan as one or more batch jobs, each continuing where the last stopped."
           if env["instance_type"].isna().any() else ""), t_env(env, stages),
        f"**Table 1. Highest throughput per GPU and prompt length** ({MODEL_NAME[PRIMARY]}, vLLM). "
        "Cost is the on-demand price divided by this throughput"
        + ("; cluster cards have no price." if cells["usd_per_hour"].isna().any() else "."), t_best(cells),
        f"**Table 2. The same with a latency limit** ({MODEL_NAME[PRIMARY]}, vLLM): the highest-throughput "
        "cell whose 95th-percentile time to first token stays under 2 s. Concurrency was tested at "
        "1, 4, 16, 32 and 64 only.", t_bounded(cells),
        f"**Table 3. vLLM against the Transformers baseline** ({MODEL_NAME[PRIMARY]}), output tokens/s.",
        t_engines(cells),
        "**Table 4. Models** (vLLM): highest throughput and its cost per prompt length, the number of tokens "
        "vLLM could keep in its key/value cache after loading the weights, and accuracy on the 450 questions.",
        t_models(cells, quality, stages),
        "**Table 5. Quality check**, 450 questions, greedy decoding.", t_quality(quality),
    ]
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    readme = ROOT / "docs" / "REPORT.md"
    text = readme.read_text()
    if BEGIN not in text or END not in text:
        print(f"docs/REPORT.md needs the two markers:\n{BEGIN}\n{END}", file=sys.stderr)
        return 1
    head, rest = text.split(BEGIN, 1)
    new = head + BEGIN + "\n\n" + build() + "\n\n" + END + rest.split(END, 1)[1]
    if args.check:
        print("report tables are up to date" if new == text else "report tables are OUT OF DATE")
        return 0 if new == text else 1
    readme.write_text(new)
    print("report tables rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main())
