from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .config import Settings, load_settings


@dataclass(frozen=True)
class ModelRuntime:
    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel
    settings: Settings

    @property
    def max_context(self) -> int:
        """Longest sequence (prompt + generated tokens) the model can attend over."""
        return int(self.model.config.max_position_embeddings)


_runtime: ModelRuntime | None = None
_lock = Lock()


def get_runtime() -> ModelRuntime:
    """Load the tokenizer and model once per process and reuse them for every request."""
    global _runtime
    if _runtime is not None:
        return _runtime
    with _lock:
        if _runtime is not None:
            return _runtime
        settings = load_settings()
        tokenizer = AutoTokenizer.from_pretrained(settings.model_id)
        model = AutoModelForCausalLM.from_pretrained(settings.model_id, dtype=settings.dtype)
        model.to(settings.device)
        model.eval()
        _runtime = ModelRuntime(tokenizer, model, settings)
        return _runtime
