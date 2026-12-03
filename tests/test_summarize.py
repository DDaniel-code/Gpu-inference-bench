"""Summary arithmetic on hand-made records."""
import numpy as np
import pandas as pd
import pytest

from gpubench import summarize

CELL = {"gpu": "a10g", "model": "m", "engine": "vllm", "prompt": "short", "concurrency": 2}


def tables():
    requests, repeats = [], []
    for rep in range(3):
        for i in range(4):
            ttft = 0.1 * (i + 1)                      # 0.1 .. 0.4
            requests.append({**CELL, "repeat": rep, "ok": True, "ttft_s": ttft, "e2e_s": ttft + 1.0,
                             "t_last_token_s": ttft + 1.0, "prompt_tokens": 250, "completion_tokens": 101})
        tok_s = [90.0, 100.0, 110.0][rep]
        repeats.append({**CELL, "repeat": rep, "n_requests": 4, "n_ok": 4, "wall_s": 404 / tok_s,
                        "output_tokens": 404, "prompt_tokens": 1000, "agg_output_tok_s": tok_s,
                        "gpu_util_mean": 90.0, "vram_peak_mib": 21000 + rep, "power_mean_w": 200.0})
    cells = [{**CELL, "status": "ok", "error": None, "warmup_s": 1.0}]
    return {"requests": pd.DataFrame(requests), "repeats": pd.DataFrame(repeats), "cells": pd.DataFrame(cells)}


def test_cell_summary():
    row = summarize.summarize_cells(tables(), summarize.price_table()).iloc[0]
    assert row["instance_type"] == "g5.xlarge" and row["usd_per_hour"] == 1.006
    assert row["n_requests"] == 12 and row["n_ok"] == 12 and row["n_repeats"] == 3
    assert row["ttft_p50_s"] == pytest.approx(0.25) and row["ttft_p95_s"] == pytest.approx(0.4)
    assert row["e2e_p50_s"] == pytest.approx(1.25)
    assert row["decode_tok_s_p50"] == pytest.approx(100.0)
    assert row["agg_tok_s_mean"] == pytest.approx(100.0) and row["agg_tok_s_std"] == pytest.approx(10.0)
    assert row["vram_peak_mib"] == 21002
    costs = [1.006 / (t * 3600) * 1e6 for t in (90.0, 100.0, 110.0)]
    assert row["usd_per_m_output_tokens"] == pytest.approx(np.mean(costs))
    assert row["output_tokens_per_joule"] == pytest.approx(0.5)


def test_repeats_with_errors_do_not_count_towards_throughput():
    t = tables()
    t["repeats"].loc[2, "n_ok"] = 3
    row = summarize.summarize_cells(t, summarize.price_table()).iloc[0]
    assert row["agg_tok_s_mean"] == pytest.approx(95.0)


def test_wilson_interval():
    lo, hi = summarize.wilson(360, 450)
    assert lo == pytest.approx(0.7606, abs=1e-3) and hi == pytest.approx(0.8344, abs=1e-3)
