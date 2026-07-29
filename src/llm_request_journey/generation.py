from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import torch

from .metrics import GenerationMetrics
from .model_runtime import ModelRuntime


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    seed: int = 7


@dataclass(frozen=True)
class TokenEvent:
    token_id: int
    text: str
    position: int
    elapsed_ms: float


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: list[int]
    metrics: GenerationMetrics


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _sample(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        cutoff = torch.topk(scaled, k=k, dim=-1).values[..., -1, None]
        scaled = torch.where(scaled < cutoff, float("-inf"), scaled)
    probabilities = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


def generate_events(
    runtime: ModelRuntime,
    prompt: str,
    config: GenerationConfig,
    metrics: GenerationMetrics,
) -> Iterator[TokenEvent]:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")

    torch.manual_seed(config.seed)
    if runtime.settings.device == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    encoded = runtime.tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(runtime.settings.device)
    attention_mask = encoded["attention_mask"].to(runtime.settings.device)
    metrics.prompt_tokens = int(input_ids.shape[-1])

    # PREFILL: process all prompt tokens and construct the layer KV caches.
    _sync(runtime.settings.device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = runtime.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
    _sync(runtime.settings.device)
    metrics.prefill_ms = (time.perf_counter() - started) * 1000

    past_key_values = output.past_key_values
    logits = output.logits[:, -1, :]

    for position in range(config.max_new_tokens):
        step_started = time.perf_counter()
        next_token = _sample(logits, config.temperature, config.top_k)
        token_id = int(next_token.item())
        text = runtime.tokenizer.decode(
            [token_id], clean_up_tokenization_spaces=False
        )
        _sync(runtime.settings.device)
        sampling_ms = (time.perf_counter() - step_started) * 1000

        if position == 0:
            metrics.first_token_sampling_ms = sampling_ms
        metrics.generated_tokens += 1

        yield TokenEvent(token_id, text, position, sampling_ms)

        if token_id == runtime.tokenizer.eos_token_id:
            return

        # DECODE: pass only the new token plus the reusable KV cache.
        _sync(runtime.settings.device)
        decode_started = time.perf_counter()
        with torch.inference_mode():
            output = runtime.model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
        _sync(runtime.settings.device)
        decode_ms = (time.perf_counter() - decode_started) * 1000
        metrics.inter_token_ms.append(decode_ms + sampling_ms)
        past_key_values = output.past_key_values
        logits = output.logits[:, -1, :]


def generate(runtime: ModelRuntime, prompt: str, config: GenerationConfig) -> GenerationResult:
    metrics = GenerationMetrics(prompt_tokens=0)
    ids: list[int] = []
    parts: list[str] = []
    for event in generate_events(runtime, prompt, config, metrics):
        ids.append(event.token_id)
        parts.append(event.text)
    return GenerationResult("".join(parts), ids, metrics)
