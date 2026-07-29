from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean


@dataclass
class GenerationMetrics:
    prompt_tokens: int
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    first_token_sampling_ms: float = 0.0
    inter_token_ms: list[float] = field(default_factory=list)

    @property
    def time_to_first_token_ms(self) -> float:
        return self.prefill_ms + self.first_token_sampling_ms

    @property
    def mean_inter_token_latency_ms(self) -> float:
        return mean(self.inter_token_ms) if self.inter_token_ms else 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        total_ms = sum(self.inter_token_ms)
        return len(self.inter_token_ms) / (total_ms / 1000.0) if total_ms else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prefill_ms": round(self.prefill_ms, 3),
            "time_to_first_token_ms": round(self.time_to_first_token_ms, 3),
            "mean_inter_token_latency_ms": round(self.mean_inter_token_latency_ms, 3),
            "decode_tokens_per_second": round(self.decode_tokens_per_second, 3),
        }
