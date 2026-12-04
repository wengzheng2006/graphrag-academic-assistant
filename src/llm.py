"""Minimal OpenAI-compatible chat client with on-disk caching.

This project deliberately uses **no embeddings**: retrieval is BM25 + knowledge
graph.  Only chat generation and LLM-as-Judge calls go through this client.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import config


def _load_dotenv(path: Path = config.ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: Path | None = None,
        timeout: int = 120,
    ) -> None:
        _load_dotenv()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "")
        self.cache_dir = Path(cache_dir or (config.CACHE_DIR / "llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.cache_hits = 0
        self.network_calls = 0

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _key(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.base_url or not self.api_key:
            raise LLMError("LLM_BASE_URL and LLM_API_KEY are required")
        cache_key = self._key({"base_url": self.base_url, "path": path, "payload": payload})
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            self.cache_hits += 1
            return json.loads(cache_path.read_text(encoding="utf-8"))
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "AI3602-FinalProject/0.1",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                cache_path.write_text(
                    json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                self.network_calls += 1
                return data
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:1000]
                except OSError:
                    detail = ""
                raise LLMError(f"HTTP {exc.code} from {self.base_url}{path}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(2.0 * attempt)
        raise LLMError(f"LLM request failed after retries: {last_error}")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        model: str | None = None,
    ) -> dict[str, Any]:
        model = model or self.model
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post("/chat/completions", payload)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected chat response: {data}") from exc
        return {
            "content": content,
            "usage": data.get("usage", {}),
            "model": model,
            "raw": data,
        }


def has_llm_config() -> bool:
    _load_dotenv()
    return bool(
        os.getenv("LLM_BASE_URL") and os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL")
    )
