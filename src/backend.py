from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    label: str
    path: str
    chat_format: str | None = None


class LlamaCppBackend:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        n_ctx: int,
        n_threads: int,
        n_gpu_layers: int,
        seed: int,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install requirements first."
            ) from exc

        model_path = Path(spec.path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Update configs/models.local.json."
            )

        kwargs: dict[str, Any] = {
            "model_path": str(model_path),
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "seed": seed,
            "verbose": False,
        }
        if n_threads > 0:
            kwargs["n_threads"] = n_threads
        if spec.chat_format:
            kwargs["chat_format"] = spec.chat_format

        self.spec = spec
        self._llm = Llama(**kwargs)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        repeat_penalty: float,
        max_tokens: int,
        seed: int,
    ) -> str:
        if hasattr(self._llm, "set_seed"):
            self._llm.set_seed(seed)

        response = self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            max_tokens=max_tokens,
        )
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"Empty or invalid model response: {response}")
        return text.strip()
