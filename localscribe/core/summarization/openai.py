"""OpenAI (GPT) summarizer backend (openai SDK, chat.completions)."""
from typing import Optional

from .base import BaseSummarizer


class OpenAISummarizer(BaseSummarizer):
    def __init__(self, api_key: str, model: str, max_tokens: int):
        super().__init__(model, max_tokens)
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def complete(self, prompt: str, system: str = "", max_tokens: Optional[int] = None) -> str:
        client = self._get_client()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens or self._max_tokens,
            messages=messages,
        )
        return resp.choices[0].message.content
