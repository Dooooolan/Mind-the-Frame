"""LLM backends: offline mock, local Ollama, OpenAI-compatible, Qwen2-VL.

Every measured condition goes through one of these backends, so the project
is LLM-centric by construction.  There is no "rule baseline" backend.

Text-only backends declare ``supports_vision=False`` and the runner feeds them
the structured evidence instead of raw pixels.  With a multimodal model, set
``llm.vision: true`` and the same prompts will also carry the annotated
images; no other code changes are needed.

The default ``mock`` backend never touches the GPU, so the whole benchmark can
be exercised on a CPU-only machine.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import requests

from .config import Config


@dataclass
class LLMResponse:
    text: str
    parsed: dict[str, Any] | None
    meta: dict[str, Any] = field(default_factory=dict)


class LLMBackend:
    name = "base"
    supports_vision = False

    def generate(
        self,
        system: str,
        user: str,
        images: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def extract_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start : pos + 1])
                    return value if isinstance(value, dict) else None
                except Exception:
                    return None
    return None


def parse_choice(text: str, options: dict[str, str]) -> str | None:
    """Extract a single option letter from model output."""
    parsed = extract_json(text)
    if parsed and isinstance(parsed.get("answer"), str):
        ans = parsed["answer"].strip().upper()
        m = re.search(r"[A-E]", ans)
        if m and m.group(0) in options:
            return m.group(0)
    if not options:
        return None
    # Prefer explicit "answer is B" / "Answer: B".
    m = re.search(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-E])\)?", text or "", re.IGNORECASE)
    if m and m.group(1).upper() in options:
        return m.group(1).upper()
    # Fall back to a standalone letter, but avoid letters inside words.
    m = re.search(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", text or "")
    if m and m.group(1) in options:
        return m.group(1)
    return None


def _b64(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Mock backend (no model, no GPU)
# ---------------------------------------------------------------------------


class MockBackend(LLMBackend):
    """Deterministic stand-in used for pipeline tests.

    ``strategy='oracle'`` echoes the gold answer and is for *plumbing tests
    only*; the runner records it in the manifest so it can never be mistaken
    for a real result.
    """

    name = "mock"

    def __init__(self, strategy: str = "oracle", seed: int = 4207):
        self.strategy = strategy
        self.seed = seed

    def generate(self, system: str, user: str, images: Sequence[str] = (), meta: dict[str, Any] | None = None) -> LLMResponse:
        meta = meta or {}
        options: dict[str, str] = meta.get("options", {})
        qid = str(meta.get("qid", ""))
        letters = sorted(options)
        if self.strategy == "oracle":
            answer = str(meta.get("answer", letters[0] if letters else "A"))
        elif self.strategy == "first":
            answer = letters[0] if letters else "A"
        elif self.strategy == "uncertain":
            answer = next((k for k, v in options.items() if "cannot be determined" in v.lower()), letters[-1] if letters else "A")
        else:
            # Stable pseudo-random choice, no global RNG state.
            h = sum(ord(c) for c in qid) + self.seed
            answer = letters[h % len(letters)] if letters else "A"
        text = json.dumps({"answer": answer, "confidence": 0.5, "reasoning": "mock"}, ensure_ascii=False)
        return LLMResponse(text=text, parsed={"answer": answer}, meta={"backend": "mock", "strategy": self.strategy})


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, cfg: Config):
        self.model = cfg.llm.model
        self.host = cfg.llm.host.rstrip("/")
        self.temperature = cfg.llm.temperature
        self.seed = cfg.llm.seed
        self.num_ctx = cfg.llm.num_ctx
        self.timeout = cfg.llm.timeout_s
        self.supports_vision = bool(cfg.llm.vision) or _looks_multimodal(self.model)

    def generate(self, system: str, user: str, images: Sequence[str] = (), meta: dict[str, Any] | None = None) -> LLMResponse:
        started = time.perf_counter()
        message: dict[str, Any] = {"role": "user", "content": user}
        if images and self.supports_vision:
            encoded = [b for b in (_b64(p) for p in images) if b]
            if encoded:
                message["images"] = encoded
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "think": False,
            "messages": [
                {"role": "system", "content": system},
                message,
            ],
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }
        response = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        if response.status_code == 400:
            # Older Ollama builds reject unknown keys; retry with the minimum.
            payload.pop("think", None)
            response = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        if response.status_code == 400:
            payload.pop("format", None)
            response = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        raw = body.get("message", {}).get("content", "")
        return LLMResponse(
            text=raw,
            parsed=extract_json(raw),
            meta={
                "backend": "ollama",
                "model": self.model,
                "vision": self.supports_vision,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "prompt_eval_count": body.get("prompt_eval_count"),
                "eval_count": body.get("eval_count"),
            },
        )


def _looks_multimodal(model: str) -> bool:
    m = model.lower()
    keys = ("llava", "vision", "qwen2-vl", "qwen2.5-vl", "qwen2vl", "qwen2.5vl", "qwen3-vl", "minicpm-v", "gemma3", "gpt-4o")
    return any(k in m for k in keys)


# ---------------------------------------------------------------------------
# Optional OpenAI-compatible VLM backend
# ---------------------------------------------------------------------------


class OpenAIBackend(LLMBackend):
    name = "openai"

    def __init__(self, cfg: Config):
        import os

        self.model = cfg.llm.api_model
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.timeout = cfg.llm.timeout_s
        self.temperature = cfg.llm.temperature
        self.supports_vision = True

    def generate(self, system: str, user: str, images: Sequence[str] = (), meta: dict[str, Any] | None = None) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for path in images:
            b = _b64(path)
            if b:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        started = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        raw = body["choices"][0]["message"]["content"]
        return LLMResponse(
            text=raw,
            parsed=extract_json(raw),
            meta={
                "backend": "openai",
                "model": self.model,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "usage": body.get("usage"),
            },
        )


# ---------------------------------------------------------------------------
# Qwen2-VL / Qwen2.5-VL via transformers
# ---------------------------------------------------------------------------


class QwenVLBackend(LLMBackend):
    """Local Qwen2-VL-7B-Instruct (or Qwen2.5-VL) through transformers.

    The model is loaded once, on the first call, and kept in memory for the
    rest of the run.  It is intentionally *not* loaded at import time, so the
    rest of the benchmark and all tests keep working on a CPU-only machine.
    """

    name = "qwen_vl"

    def __init__(self, cfg: Config):
        self.model_path = cfg.llm.model
        self.device = cfg.llm.device
        self.dtype_name = cfg.llm.dtype
        self.max_new_tokens = cfg.llm.max_new_tokens
        self.supports_vision = True
        self._model = None
        self._processor = None
        self._torch = None
        self._calls = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        if self.dtype_name == "bfloat16":
            dtype = torch.bfloat16
        elif self.dtype_name == "float16":
            dtype = torch.float16
        else:
            dtype = torch.float32
        if not torch.cuda.is_available():
            dtype = torch.float32
            self.device = "cpu"
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.model_path)
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def close(self) -> None:
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

    def generate(self, system: str, user: str, images: Sequence[str] = (), meta: dict[str, Any] | None = None) -> LLMResponse:
        self._load()
        from qwen_vl_utils import process_vision_info

        torch = self._torch
        # Qwen2-VL images vary in token count; the caching allocator otherwise
        # keeps every large block and slowly fills a 24 GB card.  Release
        # cached blocks every few calls (the previous call's tensors are gone).
        if self._calls and self._calls % 5 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._calls += 1
        content: list[dict[str, Any]] = []
        for path in images:
            content.append({"type": "image", "image": str(path)})
        content.append({"type": "text", "text": user})
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs.input_ids.shape[1]
        raw = self._processor.batch_decode(
            generated[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return LLMResponse(
            text=raw,
            parsed=extract_json(raw),
            meta={
                "backend": "qwen_vl",
                "model": self.model_path,
                "vision": True,
                "latency_seconds": round(time.perf_counter() - started, 3),
            },
        )


def build_backend(cfg: Config) -> LLMBackend:
    backend = cfg.llm.backend
    if backend == "mock":
        return MockBackend(strategy=cfg.llm.mock_strategy, seed=cfg.llm.seed)
    if backend == "ollama":
        return OllamaBackend(cfg)
    if backend == "openai":
        return OpenAIBackend(cfg)
    if backend == "qwen_vl":
        return QwenVLBackend(cfg)
    raise ValueError(f"unknown backend: {backend}")
