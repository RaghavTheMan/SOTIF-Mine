"""Ollama HTTP client with strict structured JSON decoding and VRAM lifecycle control."""

from __future__ import annotations

import base64
import copy
import re
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from sotif_mine.config import OLLAMA_BASE_URL

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", flags=re.IGNORECASE)


@dataclass(frozen=True)
class OllamaStructuredResult(Generic[T]):
    """Outcome of a single structured `/api/chat` invocation."""

    model: str
    think: bool | None
    raw_content: str
    thinking_content: str | None
    latency_ms: float
    prompt_eval_count: int | None
    eval_count: int | None
    strict_first_pass_valid: bool
    json_valid: bool
    validation_error: str | None
    parsed: T | None


def encode_image_base64(image_path: Path) -> str:
    """Read a local image file and return its base64-encoded UTF-8 string."""
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def inline_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local `#/$defs/...` `$ref` pointers so Ollama GBNF schemas need no `$defs`."""
    root = copy.deepcopy(schema)
    defs = root.pop("$defs", {}) or {}

    def _resolve(node: Any, seen: frozenset[str] = frozenset()) -> Any:
        if isinstance(node, list):
            return [_resolve(item, seen) for item in node]
        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            def_name = ref.split("/", 2)[-1]
            if def_name in defs and def_name not in seen:
                merged = copy.deepcopy(defs[def_name])
                # Preserve sibling metadata (e.g. description/default) if present.
                for k, v in node.items():
                    if k != "$ref" and k not in merged:
                        merged[k] = v
                return _resolve(merged, seen | {def_name})

        return {k: _resolve(v, seen) for k, v in node.items()}

    resolved = _resolve(root)
    assert isinstance(resolved, dict)
    return resolved


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    return stripped


class OllamaClient:
    """Lightweight synchronous Ollama HTTP client with explicit model unloading."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        default_timeout: float = 120.0,
    ) -> None:
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.default_timeout = float(default_timeout)

    def list_models(self) -> list[dict[str, Any]]:
        """Return installed models from `GET /api/tags`."""
        resp = httpx.get(f"{self.base_url}/api/tags", timeout=10.0)
        resp.raise_for_status()
        payload = resp.json()
        return list(payload.get("models", []))

    def list_running(self) -> list[dict[str, Any]]:
        """Return currently loaded models from `GET /api/ps`."""
        resp = httpx.get(f"{self.base_url}/api/ps", timeout=10.0)
        resp.raise_for_status()
        payload = resp.json()
        return list(payload.get("models", []))

    def get_model_vram_mb(self, model: str) -> float | None:
        """Return VRAM allocated in Ollama `/api/ps` for `model` in MiB, or None."""
        for entry in self.list_running():
            name = str(entry.get("name") or entry.get("model") or "")
            if name == model or name.split(":")[0] == model.split(":")[0] and name == model:
                size_vram = entry.get("size_vram")
                if isinstance(size_vram, (int, float)):
                    return round(float(size_vram) / (1024.0 * 1024.0), 2)
        return None

    def get_total_ollama_vram_mb(self) -> float:
        """Return sum of `size_vram` across all loaded Ollama models in MiB."""
        total = 0.0
        for entry in self.list_running():
            size_vram = entry.get("size_vram")
            if isinstance(size_vram, (int, float)):
                total += float(size_vram)
        return round(total / (1024.0 * 1024.0), 2)

    @staticmethod
    def sample_gpu_vram_mb() -> float | None:
        """Query total GPU memory used in MiB via `nvidia-smi`."""
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return float(first_line)
        except Exception:  # noqa: BLE001
            return None

    def unload_model(
        self,
        model: str,
        *,
        wait_timeout_s: float = 20.0,
        post_unload_sleep_s: float = 1.0,
    ) -> bool:
        """Explicitly unload `model` with `keep_alive: 0` and verify via `/api/ps`."""
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json={"model": model, "messages": [], "keep_alive": 0},
                timeout=30.0,
            )
            if resp.status_code >= 400:
                httpx.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model, "prompt": "", "keep_alive": 0},
                    timeout=30.0,
                )
        except Exception:  # noqa: BLE001
            httpx.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=30.0,
            )

        deadline = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            running = self.list_running()
            names = {str(m.get("name") or m.get("model") or "") for m in running}
            if model not in names:
                if post_unload_sleep_s > 0.0:
                    time.sleep(post_unload_sleep_s)
                return True
            time.sleep(0.25)
        return False

    def unload_all_models(
        self,
        *,
        wait_timeout_s: float = 20.0,
        post_unload_sleep_s: float = 1.0,
    ) -> list[str]:
        """Unload every model currently loaded in Ollama `/api/ps`."""
        running = self.list_running()
        unloaded: list[str] = []
        for entry in running:
            name = str(entry.get("name") or entry.get("model") or "")
            if name:
                self.unload_model(
                    name,
                    wait_timeout_s=wait_timeout_s,
                    post_unload_sleep_s=0.0,
                )
                unloaded.append(name)
        if unloaded and post_unload_sleep_s > 0.0:
            time.sleep(post_unload_sleep_s)
        return unloaded

    def chat_structured(
        self,
        model: str,
        messages: Sequence[dict[str, Any]],
        response_model: type[T],
        *,
        images_b64: Sequence[str] | None = None,
        think: bool | None = None,
        temperature: float = 0.0,
        seed: int = 42,
        num_ctx: int = 4096,
        num_predict: int = 1024,
        keep_alive: str | int = "5m",
        timeout: float | None = None,
    ) -> OllamaStructuredResult[T]:
        """Call `/api/chat` with a JSON schema `format` and parse into `response_model`."""
        msg_payload = [dict(m) for m in messages]
        if images_b64:
            # Attach base64 images to the final user message.
            for idx in range(len(msg_payload) - 1, -1, -1):
                if msg_payload[idx].get("role") == "user":
                    msg_payload[idx]["images"] = list(images_b64)
                    break

        schema = inline_json_schema(response_model.model_json_schema())
        payload: dict[str, Any] = {
            "model": model,
            "messages": msg_payload,
            "stream": False,
            "format": schema,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if think is not None:
            payload["think"] = think

        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=timeout if timeout is not None else self.default_timeout,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()

        msg = data.get("message") or {}
        raw_content = str(msg.get("content") or "")
        thinking_raw = msg.get("thinking")
        thinking_content = str(thinking_raw) if thinking_raw is not None else None
        prompt_eval_count = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")

        parsed: T | None = None
        strict_first_pass = False
        json_valid = False
        validation_error: str | None = None

        try:
            parsed = response_model.model_validate_json(raw_content)
            strict_first_pass = True
            json_valid = True
        except (ValidationError, ValueError) as exc1:
            cleaned = _strip_json_fences(raw_content)
            if cleaned != raw_content:
                try:
                    parsed = response_model.model_validate_json(cleaned)
                    json_valid = True
                except (ValidationError, ValueError) as exc2:
                    validation_error = str(exc2)
            else:
                validation_error = str(exc1)

        return OllamaStructuredResult(
            model=model,
            think=think,
            raw_content=raw_content,
            thinking_content=thinking_content,
            latency_ms=round(latency_ms, 2),
            prompt_eval_count=int(prompt_eval_count) if prompt_eval_count is not None else None,
            eval_count=int(eval_count) if eval_count is not None else None,
            strict_first_pass_valid=strict_first_pass,
            json_valid=json_valid,
            validation_error=validation_error,
            parsed=parsed,
        )
