"""Generation tests. The integration tests download distilgpt2 (about 350 MB) on first run."""
from __future__ import annotations

import pytest
import torch

from llm_request_journey.generation import (
    GenerationConfig,
    IncrementalDecoder,
    check_prompt,
    generate,
    sample_next_token,
)


def test_temperature_zero_is_greedy() -> None:
    logits = torch.tensor([[0.1, 2.0, 0.5]])
    token = sample_next_token(logits, temperature=0, top_k=0, generator=torch.Generator())
    assert token.tolist() == [[1]]


def test_top_k_one_always_picks_the_best_token() -> None:
    logits = torch.tensor([[0.1, 2.0, 0.5, 1.9]])
    gen = torch.Generator().manual_seed(0)
    picks = {sample_next_token(logits, 1.5, 1, gen).item() for _ in range(50)}
    assert picks == {1}


def test_same_seed_same_samples() -> None:
    logits = torch.randn(1, 100)

    def draw(seed: int) -> list[int]:
        gen = torch.Generator().manual_seed(seed)
        return [sample_next_token(logits, 1.0, 40, gen).item() for _ in range(20)]

    assert draw(7) == draw(7)


@pytest.fixture(scope="module")
def runtime():
    from llm_request_journey.model_runtime import get_runtime

    return get_runtime()


def test_split_character_is_held_back_until_complete(runtime) -> None:
    ids = runtime.tokenizer("😀 café")["input_ids"]
    assert len(ids) > 2  # the emoji itself is split across two byte-level tokens
    decoder = IncrementalDecoder(runtime.tokenizer)
    fragments = [decoder.push(i) for i in ids] + [decoder.flush()]
    assert "�" not in "".join(fragments)
    assert "".join(fragments) == "😀 café"


def test_prompt_longer_than_context_is_rejected(runtime) -> None:
    with pytest.raises(ValueError, match="context window"):
        check_prompt(runtime, "word " * 1000, GenerationConfig(max_new_tokens=100))


def test_one_gap_fewer_than_tokens(runtime) -> None:
    result = generate(runtime, "The capital of France is", GenerationConfig(max_new_tokens=8, temperature=0))
    m = result.metrics
    assert m.generated_tokens == len(result.token_ids)
    assert len(m.inter_token_ms) == m.generated_tokens - 1
    assert m.time_to_first_token_ms >= m.prefill_ms > 0
    assert m.stop_reason in {"eos", "max_new_tokens"}


def test_cached_decode_matches_full_recompute(runtime) -> None:
    """Greedy decoding with the KV cache must equal recomputing the whole sequence each step."""
    prompt = "Large language models generate text"
    cfg = GenerationConfig(max_new_tokens=6, temperature=0)
    cached = generate(runtime, prompt, cfg).token_ids

    ids = runtime.tokenizer(prompt, return_tensors="pt")["input_ids"]
    recomputed = []
    with torch.inference_mode():
        for _ in range(len(cached)):
            nxt = runtime.model(input_ids=ids).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            recomputed.append(int(nxt.item()))
            ids = torch.cat([ids, nxt], dim=-1)
    assert cached == recomputed
