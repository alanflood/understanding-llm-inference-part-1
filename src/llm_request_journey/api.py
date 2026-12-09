from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .generation import GenerationConfig, check_prompt, generate, generate_events
from .metrics import GenerationMetrics
from .model_runtime import ModelRuntime, get_runtime


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    get_runtime()  # load the model at start-up, not inside the first user's request
    yield


app = FastAPI(title="LLM Request Journey", version="0.2.0", lifespan=lifespan)


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject misspelt parameters

    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0, le=2)  # 0 = greedy
    top_k: int = Field(default=40, ge=0, le=500)  # 0 = no top-k filter
    seed: int = Field(default=7, ge=0)


def to_config(request: GenerationRequest) -> GenerationConfig:
    return GenerationConfig(
        request.max_new_tokens, request.temperature, request.top_k, request.seed
    )


def validated(request: GenerationRequest) -> tuple[ModelRuntime, GenerationConfig]:
    """Token-level checks that need the tokenizer, done before any response is sent."""
    runtime, config = get_runtime(), to_config(request)
    try:
        check_prompt(runtime, request.prompt, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return runtime, config


@app.get("/health")
def health() -> dict[str, str]:
    runtime = get_runtime()
    return {
        "status": "ok",
        "model": runtime.settings.model_id,
        "device": runtime.settings.device,
    }


@app.post("/generate")
def generate_text(request: GenerationRequest) -> dict[str, object]:
    runtime, config = validated(request)
    result = generate(runtime, request.prompt, config)
    return {
        "text": result.text,
        "token_ids": result.token_ids,
        "metrics": result.metrics.as_dict(),
    }


def sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/generate/stream")
def stream_text(request: GenerationRequest) -> StreamingResponse:
    runtime, config = validated(request)
    metrics = GenerationMetrics()

    def stream() -> Iterator[str]:
        yield sse("metadata", {"model": runtime.settings.model_id, "device": runtime.settings.device})
        for token in generate_events(runtime, request.prompt, config, metrics):
            yield sse("token", {
                "token_id": token.token_id,
                "text": token.text,
                "position": token.position,
                "elapsed_ms": round(token.elapsed_ms, 3),
            })
        yield sse("metrics", metrics.as_dict())
        yield sse("done", {"status": "complete"})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
