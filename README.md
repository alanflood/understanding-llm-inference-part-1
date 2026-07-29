# Understanding LLM Inference — Part 1

Companion code for **What Happens When You Send a Prompt to an LLM?**

The repository follows a real request through validation, tokenisation, prompt prefill, next-token selection, KV-cache reuse, autoregressive decoding, token streaming, and latency reporting. It deliberately implements the generation loop manually rather than hiding it behind `pipeline()`.

## Requirements

- Python 3.11+
- Internet access on first run to download `distilgpt2`
- GPU optional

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

```bash
python scripts/inspect_prompt.py --prompt "Explain why the sky is blue in one sentence."
```

## Run the streaming API

```bash
uvicorn llm_request_journey.api:app --reload
```

In a second terminal:

```bash
python scripts/client.py --prompt "Explain what an inference server does."
```

## Run a small benchmark

```bash
python scripts/benchmark.py --prompt "A concise definition of machine learning is" --runs 5
```

## Tests

```bash
pytest
```

## Initialise Git

```bash
git init
git add .
git commit -m "Add companion code for LLM request journey article"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

## Limitations

This is an educational, single-process server. It does not implement continuous batching, distributed inference, production authentication, model sharding, admission control, prefix caching, speculative decoding, or production observability.
