"""Turn the raw per-request records into the summary tables under results/summary/.

    python -m gpubench.summarize [--raw results/raw] [--out results/summary]

  cells.csv    one row per (gpu, model, engine, prompt length, concurrency)
  best.csv     for each (gpu, model, engine, prompt length): the concurrency with the highest throughput
  quality.csv  one row per (gpu, model): accuracy overall and per difficulty tier
  stages.csv   one row per (gpu, model, engine): download and start-up time, status, vLLM's key/value cache size
  env.csv      one row per gpu: instance type, GPU, driver, package versions

Percentiles pool the requests of all repeats of a cell. Throughput and cost are computed per repeat
and reported as the mean across repeats, with the standard deviation and range next to it.
Cost per million output tokens = hourly instance price / (aggregate output tokens per second * 3600) * 1e6.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .gpus import ORDER as GPU_ORDER

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["gpu", "model", "engine", "prompt", "concurrency"]
PROMPT_ORDER = {"short": 0, "medium": 1, "long": 2}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_raw(raw: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, list[dict]] = {k: [] for k in ("requests", "repeats", "cells", "quality", "stages", "env")}
    # directories that start with "_" hold logs and records that are kept but not summarised
    for gpu_dir in sorted(p for p in raw.iterdir() if p.is_dir() and not p.name.startswith("_")):
        env_path = gpu_dir / "env.json"
        if env_path.exists():
            tables["env"].append(json.loads(env_path.read_text()))
        for sdir in sorted(p for p in gpu_dir.iterdir() if p.is_dir()):
            for name in ("requests", "repeats", "cells", "quality"):
                tables[name] += read_jsonl(sdir / f"{name}.jsonl")
            if (sdir / "stage.json").exists():
                tables["stages"].append({**json.loads((sdir / "stage.json").read_text()), **kv_cache(sdir)})
    return {k: pd.DataFrame(v) for k, v in tables.items()}


def kv_cache(sdir: Path) -> dict:
    """What vLLM says in its log about the room left for key/value caches after loading the weights."""
    log = sdir / "server.log.gz"
    if not log.exists():
        return {}
    text = gzip.open(log, "rt", errors="replace").read()
    out = {}
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    if m:
        out["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    m = re.search(r"Available KV cache memory: ([\d.]+) GiB", text)
    if m:
        out["kv_cache_gib"] = float(m.group(1))
    return out


def price_table() -> dict[str, dict]:
    cfg = yaml.safe_load((ROOT / "configs" / "pricing.yaml").read_text())
    return {v["gpu_label"]: {"instance_type": k, **v} for k, v in cfg["instances"].items()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarize_cells(t: dict[str, pd.DataFrame], prices: dict[str, dict]) -> pd.DataFrame:
    rows = []
    req, rep = t["requests"], t["repeats"]
    for cell in t["cells"].to_dict("records"):
        key = {k: cell[k] for k in KEYS}
        price = prices.get(cell["gpu"], {})
        row = {**key, "instance_type": price.get("instance_type"), "usd_per_hour": price.get("usd_per_hour"),
               "status": cell["status"],
               "error": cell["error"][:120] if isinstance(cell.get("error"), str) else None,
               "warmup_s": cell.get("warmup_s")}
        mask = np.logical_and.reduce([req[k] == v for k, v in key.items()]) if len(req) else []
        r = req[mask] if len(req) else req
        mask = np.logical_and.reduce([rep[k] == v for k, v in key.items()]) if len(rep) else []
        p = rep[mask] if len(rep) else rep
        if len(r):
            ok = r[r["ok"]]
            row.update({"n_repeats": len(p), "n_requests": len(r), "n_ok": len(ok)})
        if len(r) and len(ok):
            decode = (ok["completion_tokens"] - 1) / (ok["t_last_token_s"] - ok["ttft_s"]).replace(0, np.nan)
            row.update({
                "prompt_tokens_mean": round(ok["prompt_tokens"].mean(), 1),
                "output_tokens_mean": round(ok["completion_tokens"].mean(), 1),
                "ttft_p50_s": ok["ttft_s"].quantile(0.5), "ttft_p95_s": ok["ttft_s"].quantile(0.95),
                "e2e_p50_s": ok["e2e_s"].quantile(0.5), "e2e_p95_s": ok["e2e_s"].quantile(0.95),
                "req_tok_s_p50": (ok["completion_tokens"] / ok["e2e_s"]).quantile(0.5),
                "decode_tok_s_p50": decode.quantile(0.5),
            })
        full = p[p["n_ok"] == p["n_requests"]] if len(p) else p
        if len(full):
            tok_s = full["agg_output_tok_s"]
            row.update({
                "agg_tok_s_mean": tok_s.mean(), "agg_tok_s_std": tok_s.std(ddof=1) if len(tok_s) > 1 else 0.0,
                "agg_tok_s_min": tok_s.min(), "agg_tok_s_max": tok_s.max(),
                "total_tok_s_mean": ((full["output_tokens"] + full["prompt_tokens"]) / full["wall_s"]).mean(),
                "gpu_util_mean": full["gpu_util_mean"].mean(), "vram_peak_mib": full["vram_peak_mib"].max(),
                "power_mean_w": full["power_mean_w"].mean(),
            })
            if "torch_peak_allocated_mib" in full and full["torch_peak_allocated_mib"].notna().any():
                row["torch_peak_allocated_mib"] = full["torch_peak_allocated_mib"].max()
            if price.get("usd_per_hour"):
                cost = price["usd_per_hour"] / (tok_s * 3600) * 1e6
                row.update({"usd_per_m_output_tokens": cost.mean(),
                            "usd_per_m_output_tokens_std": cost.std(ddof=1) if len(cost) > 1 else 0.0})
            if row.get("power_mean_w"):
                row["output_tokens_per_joule"] = row["agg_tok_s_mean"] / row["power_mean_w"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        # these exist only for some cells; keep their place whichever cell comes first
        tail = [c for c in ("usd_per_m_output_tokens", "usd_per_m_output_tokens_std", "output_tokens_per_joule",
                            "torch_peak_allocated_mib") if c in df]
        df = df[[c for c in df if c not in tail] + tail]
        df = df.sort_values(by=KEYS, key=lambda s: s.map(GPU_ORDER) if s.name == "gpu" else
                            (s.map(PROMPT_ORDER) if s.name == "prompt" else s)).reset_index(drop=True)
    return df


def summarize_best(cells: pd.DataFrame) -> pd.DataFrame:
    ok = cells[cells.get("agg_tok_s_mean").notna()] if "agg_tok_s_mean" in cells else cells.iloc[0:0]
    if not len(ok):
        return pd.DataFrame()
    idx = ok.groupby(["gpu", "model", "engine", "prompt"], sort=False)["agg_tok_s_mean"].idxmax()
    cols = [*KEYS, "instance_type", "usd_per_hour", "agg_tok_s_mean", "agg_tok_s_std", "ttft_p50_s", "ttft_p95_s",
            "e2e_p50_s", "e2e_p95_s", "usd_per_m_output_tokens", "usd_per_m_output_tokens_std"]
    return ok.loc[idx, [c for c in cols if c in ok]].reset_index(drop=True)


def summarize_quality(q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not len(q):
        return pd.DataFrame()
    for (gpu, model, engine), g in q.groupby(["gpu", "model", "engine"], sort=False):
        lo, hi = wilson(int(g["correct"].sum()), len(g))
        row = {"gpu": gpu, "model": model, "engine": engine, "n": len(g), "correct": int(g["correct"].sum()),
               "accuracy": g["correct"].mean(), "ci95_low": lo, "ci95_high": hi,
               "invalid": int((g["parse"] == "invalid").sum()), "lenient": int((g["parse"] == "lenient").sum()),
               "errors": int(g["error"].notna().sum())}
        for tier in ("easy", "medium", "hard"):
            tg = g[g["tier"] == tier]
            row[f"n_{tier}"] = len(tg)
            row[f"accuracy_{tier}"] = tg["correct"].mean() if len(tg) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_env(env: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e in env.to_dict("records"):
        gpu = e.get("gpu") if isinstance(e.get("gpu"), dict) else {}
        pk = e.get("packages") or {}
        # runs on a batch cluster: one entry per job, which can land in different partitions and on different CPUs
        calls = e.get("calls") if isinstance(e.get("calls"), list) else []
        hosts = [c.get("host") or {} for c in calls] or ([e["host"]] if isinstance(e.get("host"), dict) else [])
        several = lambda key: "; ".join(sorted({str(h[key]) for h in hosts if h.get(key)})) or None  # noqa: E731
        rows.append({"gpu": e.get("gpu_label"), "instance_type": e.get("instance_type"), "ami_id": e.get("ami_id"),
                     "availability_zone": e.get("availability_zone"), "gpu_name": gpu.get("name"),
                     "driver": gpu.get("driver_version"), "gpu_memory_mib": gpu.get("memory_total_mib"),
                     "python": e.get("python"), "torch_cuda": e.get("torch_cuda"),
                     **{p: pk.get(p) for p in ("vllm", "torch", "transformers", "tokenizers", "accelerate")},
                     "harness_version": e.get("harness_version"), "started_utc": e.get("started_utc"),
                     "finished_utc": e.get("finished_utc"), "site": several("site"),
                     "slurm_partitions": several("slurm_partition"), "cpu_model": several("cpu_model"),
                     "jobs": len(calls) or None,
                     "stages_planned": len((e.get("plan") or {}).get("stages") or []) or None})
    df = pd.DataFrame(rows)
    return df.sort_values("gpu", key=lambda s: s.map(GPU_ORDER)).reset_index(drop=True) if len(df) else df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = load_raw(Path(args.raw))
    cells = summarize_cells(t, price_table())
    stages = t["stages"]
    if len(stages):
        keep = ["gpu", "model", "engine", "status", "repo", "revision", "license", "download_s", "startup_s",
                "kv_cache_tokens", "kv_cache_gib", "error"]
        stages = stages[[c for c in keep if c in stages]]
    tables = {"cells": cells, "best": summarize_best(cells), "quality": summarize_quality(t["quality"]),
              "stages": stages, "env": summarize_env(t["env"])}
    for name, df in tables.items():
        # five significant digits for measurements; counts and sizes (whole numbers) are written exactly
        for col in df.select_dtypes("float").columns:
            if df[col].notna().any() and (df[col].dropna() % 1 == 0).all():
                df[col] = df[col].astype("Int64")
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.5g")
        print(f"{name}.csv: {len(df)} rows")


if __name__ == "__main__":
    main()
