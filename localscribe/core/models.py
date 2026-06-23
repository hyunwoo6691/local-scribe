from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class TranscriptChunk:
    timestamp: str
    speaker: str
    text: str
    language: str
    confidence: float
    start: float = 0.0  # seconds from recording start (used to merge channels)


@dataclass
class SessionMeta:
    start_time: datetime
    mode: str
    language: str
    duration_seconds: int = 0


@dataclass
class MeetingResult:
    meta: SessionMeta
    transcript: list[TranscriptChunk]
    summary: str
    raw_audio_path: Optional[str] = None
