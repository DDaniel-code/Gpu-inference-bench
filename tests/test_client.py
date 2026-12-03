"""The load generator must report the timings the stub server was configured to have."""
import asyncio
import statistics

import pytest

from gpubench import prompts
from gpubench.client import RequestSpec, run_load

TTFT, INTERVAL, N_OUT = 0.10, 0.010, 20


def specs(label: str, n: int) -> list[RequestSpec]:
    return [RequestSpec(prompts.prompt_id(label, i), prompts.messages(label, i), max_tokens=N_OUT, min_tokens=N_OUT)
            for i in range(n)]


def test_timings_match_the_server(stub):
    url = stub(f"--ttft-base={TTFT}", f"--token-interval={INTERVAL}")
    results, wall = asyncio.run(run_load(url, "stub", specs("short", 8), concurrency=4))
    assert len(results) == 8 and all(r.ok for r in results)
    expected_e2e = TTFT + (N_OUT - 1) * INTERVAL
    for r in results:
        assert r.completion_tokens == N_OUT and r.n_chunks == N_OUT
        # A measured time can never be shorter than what the server slept; a busy test machine can make
        # it longer, so the upper bounds are loose and the medians below are the real check.
        assert TTFT - 0.005 <= r.ttft_s < TTFT + 0.3
        assert expected_e2e - 0.005 <= r.e2e_s < expected_e2e + 0.4
        assert r.t_last_token_s - r.ttft_s >= (N_OUT - 1) * INTERVAL - 0.01
    assert statistics.median(r.ttft_s for r in results) == pytest.approx(TTFT, abs=0.05)
    assert statistics.median(r.e2e_s for r in results) == pytest.approx(expected_e2e, abs=0.06)
    # 8 requests, 4 at a time -> two rounds
    assert 2 * expected_e2e - 0.01 <= wall < 2 * expected_e2e + 0.5
    assert [r.prompt_id for r in results] == [f"short-{i:03d}" for i in range(8)]


def test_concurrency_is_respected(stub):
    import json
    import urllib.request

    url = stub("--ttft-base=0.05", "--token-interval=0.005")
    asyncio.run(run_load(url, "stub", specs("short", 12), concurrency=3))
    stats = json.load(urllib.request.urlopen(f"{url}/stats"))
    assert stats["max_active"] == 3


def test_prompt_length_changes_ttft(stub):
    url = stub("--ttft-base=0.02", "--ttft-per-char=0.00001", "--token-interval=0.002")
    short, _ = asyncio.run(run_load(url, "stub", specs("short", 2), concurrency=1))
    long, _ = asyncio.run(run_load(url, "stub", specs("long", 2), concurrency=1))
    assert long[0].ttft_s - short[0].ttft_s == pytest.approx(0.00001 * (22540 - 763), abs=0.08)
    assert long[0].prompt_tokens > 20 * short[0].prompt_tokens


def test_server_errors_are_recorded_not_raised(stub):
    url = stub("--fail-over-chars=5000")
    results, _ = asyncio.run(run_load(url, "stub", specs("medium", 4), concurrency=2))
    assert all(not r.ok and "HTTP 500" in r.error for r in results)


def test_unreachable_server_is_an_error_record():
    results, _ = asyncio.run(run_load("http://127.0.0.1:9", "stub", specs("short", 2), concurrency=2,
                                      request_timeout_s=5))
    assert all(not r.ok and r.error for r in results)
