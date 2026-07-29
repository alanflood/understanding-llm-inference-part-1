from __future__ import annotations

import argparse

from llm_request_journey.generation import GenerationConfig, generate
from llm_request_journey.model_runtime import get_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    args = parser.parse_args()

    runtime = get_runtime()
    encoded = runtime.tokenizer(args.prompt, return_tensors="pt")
    ids = encoded["input_ids"][0].tolist()

    print(f"Model: {runtime.settings.model_id}")
    print(f"Device: {runtime.settings.device}")
    print(f"Input shape: {tuple(encoded['input_ids'].shape)}")
    print("\nPrompt tokens:")
    for index, token_id in enumerate(ids):
        piece = runtime.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        print(f"  {index:>3}: id={token_id:<6} text={piece!r}")

    result = generate(runtime, args.prompt, GenerationConfig(max_new_tokens=args.max_new_tokens))
    print("\nGenerated continuation:")
    print(result.text)
    print("\nMetrics:")
    for key, value in result.metrics.as_dict().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
