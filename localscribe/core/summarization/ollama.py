"""Ollama (local) summarizer backend.

Talks to a locally running Ollama server over HTTP (no SDK needed). No prompt caching,
so the rules block is sent every call. Failures (server down, model not pulled) raise a
clear error the pipeline turns into a graceful skip.
"""
import json
import urllib.error
import urllib.request
from typing import Optional

from .base import BaseSummarizer


class OllamaSummarizer(BaseSummarizer):
    def __init__(self, base_url: str, model: str, max_tokens: int):
        super().__init__(model, max_tokens)
        self._base_url = base_url.rstrip("/")

    def complete(self, prompt: str, system: str = "", max_tokens: Optional[int] = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens or self._max_tokens},
        }
        req = urllib.request.Request(
            self._base_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace") if hasattr(e, "read") else ""
            raise RuntimeError(
                f"Ollama returned {e.code} for model '{self._model}'. "
                f"Is the model pulled (`ollama pull {self._model}`)? {body}".strip()
            )
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama not reachable at {self._base_url} ({e.reason}). "
                "Is the Ollama app running?"
            )
        return data.get("message", {}).get("content", "")
