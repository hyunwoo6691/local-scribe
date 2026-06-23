"""Claude (Anthropic) summarizer backend.

Keeps prompt caching on the system (rules) block — static across calls, so repeated
summaries reuse the cached prefix.
"""
from typing import Optional

from .base import BaseSummarizer


class ClaudeSummarizer(BaseSummarizer):
    def __init__(self, api_key: str, model: str, max_tokens: int):
        super().__init__(model, max_tokens)
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def _summarize_chat(self, system: str, user: str) -> str:
        client = self._get_client()
        message = client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text

    def complete(self, prompt: str, system: str = "", max_tokens: Optional[int] = None) -> str:
        """Generic single-turn completion. Used for tasks like speaker identification."""
        client = self._get_client()
        kwargs = {
            "model": self._model,
            "max_tokens": max_tokens or self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        message = client.messages.create(**kwargs)
        return message.content[0].text
