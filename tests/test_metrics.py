from llm_request_journey.metrics import GenerationMetrics


def test_ttft() -> None:
    metrics = GenerationMetrics(prompt_tokens=10, prefill_ms=20.0, first_token_sampling_ms=2.0)
    assert metrics.time_to_first_token_ms == 22.0


def test_mean_inter_token_latency() -> None:
    metrics = GenerationMetrics(prompt_tokens=10, inter_token_ms=[4.0, 6.0])
    assert metrics.mean_inter_token_latency_ms == 5.0


def test_decode_tokens_per_second() -> None:
    metrics = GenerationMetrics(prompt_tokens=10, inter_token_ms=[10.0] * 4)
    assert metrics.decode_tokens_per_second == 100.0


def test_empty_decode_metrics() -> None:
    metrics = GenerationMetrics(prompt_tokens=10)
    assert metrics.mean_inter_token_latency_ms == 0.0
    assert metrics.decode_tokens_per_second == 0.0
