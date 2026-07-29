from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .config import Settings, load_settings


@dataclass(frozen=True)
class ModelRuntime:
    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel
    settings: Settings


_runtime: ModelRuntime | None = None
_lock = Lock()


def get_runtime() -> ModelRuntime:
    global _runtime
    if _runtime is not None:
        return _runtime
    with _lock:
        if _runtime is not None:
            return _runtime
        settings = load_settings()
        tokenizer = AutoTokenizer.from_pretrained(settings.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            settings.model_id,
            torch_dtype=settings.dtype,
        )
        model.to(settings.device)
        model.eval()
        _runtime = ModelRuntime(tokenizer, model, settings)
        return _runtime
