# Understanding LLM Inference: Part 1

Companion code for the article [What Happens When You Send a Prompt to an LLM?](article/what-happens-when-you-send-a-prompt-to-an-llm.md) on [The Confidence Interval](https://theconfidenceinterval.com).

The repository follows one request through validation, tokenisation, prompt prefill, next-token selection, KV-cache reuse, autoregressive decoding, token streaming and latency reporting. It implements the generation loop by hand rather than hiding it behind `pipeline()` or `model.generate()`, so every stage is visible.

## Requirements

- Python 3.11+
- Internet access on first run, to download `distilgpt2` (about 350 MB)
- A GPU is optional: the example runs comfortably on a laptop CPU

Tested with PyTorch 2.15 and Transformers 5.27. Transformers 5.x renamed the
`past_key_values` argument to `cache`, so the code needs `transformers>=5.27`.

## Setup

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Inspect a prompt

Prints the prompt's tokens, generates a continuation and reports latency metrics.

```bash
python scripts/inspect_prompt.py --prompt "Explain why the sky is blue in one sentence."
```

## Run the streaming API

```bash
uvicorn llm_request_journey.api:app --reload
```

The model loads once at start-up. In a second terminal:

```bash
python scripts/client.py --prompt "Explain what an inference server does."
```

Or watch the raw Server-Sent Events:

```bash
curl -N -X POST localhost:8000/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain what an inference server does.", "max_new_tokens": 3}'
```

Requests whose prompt plus `max_new_tokens` exceeds the model's 1,024-token
context window are rejected with HTTP 400; unknown fields are rejected with 422.

## Run a small benchmark

Greedy decoding, one warm-up run, then the mean of `--runs` timed runs:

```bash
python scripts/benchmark.py --prompt "A concise definition of machine learning is" --runs 5
```

## Configuration

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ID` | `distilgpt2` | Any Hugging Face causal language model |
| `DEVICE` | auto (`cuda`, then `mps`, then `cpu`) | Execution device |
| `TORCH_DTYPE` | `float16` on CUDA, otherwise `float32` | `float32`, `float16` or `bfloat16` |

## Tests

```bash
pytest
```

The tests include a check that decoding with the KV cache produces exactly the
same tokens as recomputing the whole sequence at every step. Most tests load
`distilgpt2`, so the first run needs the download.

## Limitations

This is an educational, single-process server. It does not implement continuous batching, distributed inference, production authentication, model sharding, admission control, prefix caching, speculative decoding or production observability.
