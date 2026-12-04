"""Batching and streaming logic of the Transformers baseline, with a tiny randomly initialised model on the CPU.

No weights are downloaded: the model has two small layers and the tokenizer is trained on the fly.
Skipped when torch / transformers are not installed.
"""
import asyncio
import json
import threading
import time
import urllib.request

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import uvicorn  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from conftest import free_port  # noqa: E402
from gpubench import prompts  # noqa: E402
from gpubench.client import RequestSpec, run_load  # noqa: E402
from gpubench.hf_server import Engine, create_app  # noqa: E402

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
N_OUT = 12


@pytest.fixture(scope="module")
def server():
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"]
    tok.train_from_iterator([prompts.corpus()[:200_000]], trainers.WordLevelTrainer(vocab_size=2000, special_tokens=special))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
                                                     eos_token="<|im_end|>", chat_template=CHATML)
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=tokenizer.vocab_size + 8, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    model = transformers.AutoModelForCausalLM.from_config(config)
    engine = Engine(model, tokenizer, max_batch_size=4, max_wait_ms=300)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(engine, "tiny"), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(f"{url}/health", timeout=1)
            break
        except OSError:
            time.sleep(0.05)
    yield url, engine
    srv.should_exit = True
    thread.join(timeout=10)


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=10))


def specs(n: int) -> list[RequestSpec]:
    # Different lengths on purpose, so the batch needs padding.
    msgs = [[{"role": "user", "content": prompts.passage("short", i)[: 80 + 40 * i]}] for i in range(n)]
    return [RequestSpec(f"p{i}", m, max_tokens=N_OUT, min_tokens=N_OUT) for i, m in enumerate(msgs)]


def test_concurrent_requests_share_one_generate_call(server):
    url, engine = server
    post(f"{url}/config", {"max_batch_size": 4})
    post(f"{url}/stats/reset", {})
    results, _ = asyncio.run(run_load(url, "tiny", specs(4), concurrency=4))
    assert all(r.ok for r in results), [r.error for r in results]
    stats = json.load(urllib.request.urlopen(f"{url}/stats"))
    assert stats["batches"] == 1 and stats["batch_sizes"] == [4]
    for r in results:
        assert r.completion_tokens == N_OUT and r.n_chunks == N_OUT and r.finish_reason == "length"
    # every request must have received its own row of the batch
    texts = [engine.tok.apply_chat_template(s.messages, tokenize=False, add_generation_prompt=True) for s in specs(4)]
    enc = engine.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    assert [r.prompt_tokens for r in results] == enc["attention_mask"].sum(dim=1).tolist()
    assert len(set(r.prompt_tokens for r in results)) == 4
    with torch.inference_mode():
        out = engine.model.generate(**enc, max_new_tokens=N_OUT, min_new_tokens=N_OUT, do_sample=False,
                                    repetition_penalty=1.0, pad_token_id=engine.tok.pad_token_id)
    for row, r in enumerate(results):
        new = out[row, enc["input_ids"].shape[1]:].tolist()
        assert r.text == "".join(engine.tok.decode([t], skip_special_tokens=True) or " " for t in new)


def test_batch_size_one_means_sequential(server):
    url, _ = server
    post(f"{url}/config", {"max_batch_size": 1})
    post(f"{url}/stats/reset", {})
    results, _ = asyncio.run(run_load(url, "tiny", specs(3), concurrency=3))
    assert all(r.ok for r in results)
    stats = json.load(urllib.request.urlopen(f"{url}/stats"))
    assert stats["batch_sizes"] == [1, 1, 1]
    # the requests ran one after another, so their first tokens arrive in order
    assert results[0].ttft_s < results[1].ttft_s < results[2].ttft_s


def test_out_of_memory_fails_the_batch_but_not_the_server(server, monkeypatch):
    url, engine = server
    post(f"{url}/config", {"max_batch_size": 2})

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(engine.model, "generate", boom)
    results, _ = asyncio.run(run_load(url, "tiny", specs(2), concurrency=2))
    assert all(not r.ok and "out of memory" in r.error for r in results)
    monkeypatch.undo()
    results, _ = asyncio.run(run_load(url, "tiny", specs(2), concurrency=2))
    assert all(r.ok for r in results)


def test_non_streaming_reply(server):
    url, _ = server
    post(f"{url}/config", {"max_batch_size": 1})
    reply = post(f"{url}/v1/chat/completions", {"model": "tiny", "max_tokens": 5, "min_tokens": 5,
                                                "messages": [{"role": "user", "content": "First Citizen speak"}]})
    assert reply["usage"]["completion_tokens"] == 5 and isinstance(reply["choices"][0]["message"]["content"], str)


def test_lists_its_model_name(server):
    """The runner uses this to tell its own server from another one on the same port."""
    url, _ = server
    listed = json.load(urllib.request.urlopen(f"{url}/v1/models", timeout=10))
    assert [m["id"] for m in listed["data"]] == ["tiny"]
