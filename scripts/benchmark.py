from __future__ import annotations

import argparse
from statistics import mean

from llm_request_journey.generation import GenerationConfig, generate
from llm_request_journey.model_runtime import get_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")

    runtime = get_runtime()
    config = GenerationConfig(args.max_new_tokens, 0.0, 0, 7)
    generate(runtime, args.prompt, config)  # warm-up
    results = [generate(runtime, args.prompt, config).metrics for _ in range(args.runs)]

    print(f"Model: {runtime.settings.model_id}")
    print(f"Device: {runtime.settings.device}")
    print(f"Mean prefill ms: {mean(x.prefill_ms for x in results):.3f}")
    print(f"Mean TTFT ms: {mean(x.time_to_first_token_ms for x in results):.3f}")
    print(f"Mean inter-token ms: {mean(x.mean_inter_token_latency_ms for x in results):.3f}")
    print(f"Mean decode tokens/s: {mean(x.decode_tokens_per_second for x in results):.3f}")


if __name__ == "__main__":
    main()
