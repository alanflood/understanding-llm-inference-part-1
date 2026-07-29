from __future__ import annotations

import os
from dataclasses import dataclass

import torch


def detect_device() -> str:
    requested = os.getenv("DEVICE")
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    requested = os.getenv("TORCH_DTYPE", "").lower()
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested:
        if requested not in mapping:
            raise ValueError("TORCH_DTYPE must be float32, float16, or bfloat16")
        return mapping[requested]
    return torch.float16 if device == "cuda" else torch.float32


@dataclass(frozen=True)
class Settings:
    model_id: str
    device: str
    dtype: torch.dtype


def load_settings() -> Settings:
    device = detect_device()
    return Settings(
        model_id=os.getenv("MODEL_ID", "distilgpt2"),
        device=device,
        dtype=resolve_dtype(device),
    )
