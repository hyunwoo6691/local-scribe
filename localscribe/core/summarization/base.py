"""Summarizer abstraction.

Shared logic lives here (system prompt = rules + date anchor, user message format,
and the deterministic {{REL:...}} date resolution). Each backend only implements the
"send system+user, return text" LLM call. This keeps the accuracy devices (prompt
caching candidate text, glossary/rules, date tokens) identical across providers.
"""
from datetime import datetime
from typing import Optional, Protocol, runtime_checkable

from ..models import TranscriptChunk
from .date_resolver import resolve

# Static instruction (safe to keep in a cached system block). The model must NOT do
# date arithmetic — it emits relative expressions as tokens and code resolves them.
_DATE_ANCHOR = (
    "\n\nFor each Action Item deadline:\n"
    "- If the meeting stated an explicit absolute date, write it as YYYY-MM-DD.\n"
    "- If the meeting used a RELATIVE expression (e.g. \"tomorrow\", \"this Friday\", "
    "\"next Wednesday\", \"in 3 days\", \"내일\", \"이번 주 금요일\"), do NOT calculate a "
    "calendar date yourself. Output the expression verbatim wrapped in a token: "
    "{{REL:<expression>}} — e.g. {{REL:tomorrow}}, {{REL:this friday}}, "
    "{{REL:next wednesday}}, {{REL:이번주 금요일}}. The system resolves these to absolute "
    "dates afterward.\n"
    "- If no deadline was mentioned, write — (an em dash). Never invent or guess a date.\n"
    "Never compute, infer, or guess a calendar date for a relative expression — always emit the token."
)

_SYSTEM_PREFIX = "You are a meeting summarizer. Follow these rules strictly:\n\n"


def build_system(rules: str) -> str:
    return _SYSTEM_PREFIX + rules + _DATE_ANCHOR


def build_user(transcript: list[TranscriptChunk], language: str, meeting_date: datetime) -> str:
    transcript_text = "\n".join(
        f"[{c.timestamp}] {c.speaker}: {c.text}" for c in transcript
    )
    date_line = f"{meeting_date.strftime('%Y-%m-%d')} ({meeting_date.strftime('%A')})"
    return (
        f"Meeting date: {date_line}\n"
        f"Meeting language: {language}\n\n"
        f"Transcript:\n{transcript_text}\n\n"
        "Generate the meeting summary now."
    )


@runtime_checkable
class Summarizer(Protocol):
    def summarize(self, transcript: list[TranscriptChunk], language: str,
                  rules: str, meeting_date: datetime) -> str: ...
    def complete(self, prompt: str, system: str = "", max_tokens: Optional[int] = None) -> str: ...


class SummarizerUnavailable(RuntimeError):
    """Raised when the configured summarizer can't be constructed (e.g. missing API key).
    Callers should treat this as 'skip summary, keep the transcript' — never fatal."""


class BaseSummarizer:
    """Implements the shared summarize() pipeline. Backends override _summarize_chat
    (or complete) with their actual LLM call."""

    def __init__(self, model: str, max_tokens: int):
        self._model = model
        self._max_tokens = max_tokens

    @property
    def model(self) -> str:
        return self._model

    def summarize(self, transcript, language, rules, meeting_date) -> str:
        system = build_system(rules)
        user = build_user(transcript, language, meeting_date)
        text = self._summarize_chat(system, user)
        # Deterministically resolve {{REL:...}} relative-date tokens to absolute dates.
        return resolve(text, meeting_date)

    def _summarize_chat(self, system: str, user: str) -> str:
        """Default: route through complete(). Claude overrides to use prompt caching."""
        return self.complete(user, system=system)

    def complete(self, prompt: str, system: str = "", max_tokens: Optional[int] = None) -> str:
        raise NotImplementedError


def make_summarizer(config: dict) -> Summarizer:
    """Build the configured Summarizer. Raises SummarizerUnavailable when required
    credentials are missing (callers skip the summary gracefully)."""
    from ..config import get_api_key
    scfg = config.get("summarization", {}) or {}
    provider = (scfg.get("provider") or "claude").lower()
    max_tokens = scfg.get("max_tokens", 8192)
    source = config.get("_source")

    if provider == "claude":
        from .claude import ClaudeSummarizer
        api_key = get_api_key("ANTHROPIC_API_KEY", source)
        if not api_key:
            raise SummarizerUnavailable("ANTHROPIC_API_KEY not set")
        model = (scfg.get("claude") or {}).get("model") or scfg.get("model") \
            or "claude-haiku-4-5-20251001"
        return ClaudeSummarizer(api_key=api_key, model=model, max_tokens=max_tokens)

    if provider == "ollama":
        from .ollama import OllamaSummarizer
        ocfg = scfg.get("ollama") or {}
        return OllamaSummarizer(
            base_url=ocfg.get("base_url", "http://localhost:11434"),
            model=ocfg.get("model", "llama3.1:8b"),
            max_tokens=max_tokens,
        )

    if provider == "openai":
        from .openai import OpenAISummarizer
        api_key = get_api_key("OPENAI_API_KEY", source)
        if not api_key:
            raise SummarizerUnavailable("OPENAI_API_KEY not set")
        ocfg = scfg.get("openai") or {}
        return OpenAISummarizer(api_key=api_key, model=ocfg.get("model", "gpt-4o-mini"),
                                max_tokens=max_tokens)

    raise SummarizerUnavailable(f"unknown summarization provider: {provider}")
