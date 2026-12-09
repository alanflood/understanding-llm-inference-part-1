from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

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
    token_id: int  # -1 for a final fragment flushed after generation stops
    text: str
    position: int
    elapsed_ms: float  # time since the request reached generate_events()


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: list[int]
    metrics: GenerationMetrics


def _sync(device: str) -> None:
    """Wait for queued GPU work so wall-clock timings measure the real computation."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def check_prompt(runtime: ModelRuntime, prompt: str, config: GenerationConfig) -> int:
    """Reject requests the model cannot serve. Returns the prompt length in tokens."""
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    prompt_tokens = len(runtime.tokenizer(prompt)["input_ids"])
    needed = prompt_tokens + config.max_new_tokens
    if needed > runtime.max_context:
        raise ValueError(
            f"Prompt ({prompt_tokens} tokens) plus max_new_tokens ({config.max_new_tokens}) "
            f"exceeds the model's context window of {runtime.max_context} tokens"
        )
    return prompt_tokens


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Turn final-position logits [batch, vocab] into one token ID per sequence."""
    if temperature <= 0:  # temperature 0 means greedy decoding
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits.float() / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        cutoff = torch.topk(scaled, k=k, dim=-1).values[..., -1, None]
        scaled = torch.where(scaled < cutoff, float("-inf"), scaled)
    probabilities = torch.softmax(scaled, dim=-1)
    # Sample on the CPU with a per-request generator, so a seed gives the same
    # tokens on every device and concurrent requests never share random state.
    choice = torch.multinomial(probabilities.cpu(), num_samples=1, generator=generator)
    return choice.to(logits.device)


class IncrementalDecoder:
    """Turn a growing list of token IDs into text fragments that are safe to stream.

    Byte-level tokenizers can split one character (an accented letter, an emoji)
    across several tokens. Decoding each token on its own would stream U+FFFD
    replacement characters, so we decode the whole sequence and hold back a
    trailing incomplete character until the next token completes it.
    """

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._emitted = ""

    def _decode(self) -> str:
        return self._tokenizer.decode(self._ids, clean_up_tokenization_spaces=False)

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._decode()
        if text.endswith("�") or not text.startswith(self._emitted):
            return ""
        fragment = text[len(self._emitted):]
        self._emitted = text
        return fragment

    def flush(self) -> str:
        """Whatever is still held back when generation stops."""
        text = self._decode()
        fragment = text[len(self._emitted):] if text.startswith(self._emitted) else ""
        self._emitted = text
        return fragment


def generate_events(
    runtime: ModelRuntime,
    prompt: str,
    config: GenerationConfig,
    metrics: GenerationMetrics,
) -> Iterator[TokenEvent]:
    device = runtime.settings.device
    request_started = time.perf_counter()
    check_prompt(runtime, prompt, config)
    generator = torch.Generator().manual_seed(config.seed)

    # TOKENISE and move the tensors to the model's device.
    started = time.perf_counter()
    encoded = runtime.tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    metrics.prompt_tokens = int(input_ids.shape[-1])
    metrics.tokenize_ms = _ms_since(started)

    # PREFILL: process all prompt tokens and build every layer's KV cache.
    _sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = runtime.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    _sync(device)
    metrics.prefill_ms = _ms_since(started)

    kv_cache = output.cache  # keys and values for every layer and prompt position
    logits = output.logits[:, -1, :]
    decoder = IncrementalDecoder(runtime.tokenizer)
    decode_ms = 0.0
    metrics.stop_reason = "max_new_tokens"

    for position in range(config.max_new_tokens):
        started = time.perf_counter()
        next_token = sample_next_token(logits, config.temperature, config.top_k, generator)
        token_id = int(next_token.item())  # .item() waits for the device
        sample_ms = _ms_since(started)

        if token_id == runtime.tokenizer.eos_token_id:
            metrics.stop_reason = "eos"  # the end-of-sequence token is never streamed
            break

        if position == 0:
            metrics.time_to_first_token_ms = _ms_since(request_started)
        else:
            metrics.inter_token_ms.append(decode_ms + sample_ms)
        metrics.generated_tokens += 1
        yield TokenEvent(token_id, decoder.push(token_id), position, _ms_since(request_started))

        if position == config.max_new_tokens - 1:
            break  # no forward pass for a token that will never be sampled

        # DECODE: pass only the new token plus the reusable KV cache.
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=-1)
        _sync(device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = runtime.model(
                input_ids=next_token,
                attention_mask=attention_mask,
                cache=kv_cache,
                use_cache=True,
            )
        _sync(device)
        decode_ms = _ms_since(started)
        kv_cache = output.cache
        logits = output.logits[:, -1, :]

    tail = decoder.flush()
    if tail:
        yield TokenEvent(-1, tail, metrics.generated_tokens, _ms_since(request_started))


def generate(runtime: ModelRuntime, prompt: str, config: GenerationConfig) -> GenerationResult:
    metrics = GenerationMetrics()
    ids: list[int] = []
    parts: list[str] = []
    for event in generate_events(runtime, prompt, config, metrics):
        if event.token_id >= 0:
            ids.append(event.token_id)
        parts.append(event.text)
    return GenerationResult("".join(parts), ids, metrics)
