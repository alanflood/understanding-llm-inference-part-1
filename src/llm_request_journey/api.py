from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .generation import GenerationConfig, generate, generate_events
from .metrics import GenerationMetrics
from .model_runtime import get_runtime

app = FastAPI(title="LLM Request Journey", version="0.1.0")


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0, le=2)
    top_k: int = Field(default=40, ge=0, le=500)
    seed: int = Field(default=7, ge=0)


def to_config(request: GenerationRequest) -> GenerationConfig:
    return GenerationConfig(
        request.max_new_tokens, request.temperature, request.top_k, request.seed
    )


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
    try:
        result = generate(get_runtime(), request.prompt, to_config(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "text": result.text,
        "token_ids": result.token_ids,
        "metrics": result.metrics.as_dict(),
    }


def sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/generate/stream")
def stream_text(request: GenerationRequest) -> StreamingResponse:
    runtime = get_runtime()
    metrics = GenerationMetrics(prompt_tokens=0)

    def stream() -> Iterator[str]:
        yield sse("metadata", {"model": runtime.settings.model_id, "device": runtime.settings.device})
        try:
            for token in generate_events(runtime, request.prompt, to_config(request), metrics):
                yield sse("token", {
                    "token_id": token.token_id,
                    "text": token.text,
                    "position": token.position,
                    "elapsed_ms": round(token.elapsed_ms, 3),
                })
        except ValueError as exc:
            yield sse("error", {"detail": str(exc)})
            return
        yield sse("metrics", metrics.as_dict())
        yield sse("done", {"status": "complete"})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
