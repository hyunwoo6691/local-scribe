"""Batch transcription of a finished recording via MLX Whisper (Apple Silicon GPU).

Runs once on the full recording at end-of-meeting — full context, no real-time
chunking, so accuracy is far better than the old per-chunk streamer. Audio is read
with the stdlib `wave` module (no ffmpeg) and passed to mlx_whisper as float32.

Recordings are STEREO: left = system (remote), right = mic (you). Each channel is
transcribed independently, then merged by timestamp with per-speaker labels. This
cleanly handles overlapping speech and attributes who said what.
"""
import wave
from typing import Callable, Optional

import numpy as np

from ..models import TranscriptChunk

SPEAKER_SYSTEM = "Remote"
SPEAKER_MIC = "Me"
_SILENCE_RMS = 0.001
_MIN_ACTIVE_FRACTION = 0.05  # skip a channel with <5% sustained-energy frames (dead mic)

# Phrases Whisper hallucinates on silence/near-silence. Used to detect and drop a
# channel that produced no real speech (common for a near-dead AirPods mic).
_FILLER = {
    "thank you", "thanks", "thank you.", "thank you very much",
    "good morning", "good afternoon", "good evening", "good night",
    "hello", "hi", "bye", "bye-bye", "okay", "ok", "yeah", "you",
    "한국어 자막 제공", "시청해주셔서 감사합니다", "구독과 좋아요",
}


def _norm(text: str) -> str:
    return "".join(c for c in text.lower().strip() if c.isalnum() or c.isspace()).strip()


def _is_repetition_spam(text: str) -> bool:
    """True for Whisper's silence-hallucination loops, e.g. 'La La La La ...' or
    a single phrase repeated — low unique-word ratio over many words."""
    words = _norm(text).split()
    if len(words) < 6:
        return False
    return len(set(words)) / len(words) < 0.3


def _filter_hallucinations(chunks: list[TranscriptChunk]) -> list[TranscriptChunk]:
    """Drop repetition spam, collapse consecutive duplicates, and drop the whole
    channel if it has no real speech (dominated by filler / hallucination)."""
    if not chunks:
        return chunks
    collapsed: list[TranscriptChunk] = []
    for c in chunks:
        if _is_repetition_spam(c.text):
            continue
        if collapsed and _norm(c.text) == _norm(collapsed[-1].text):
            continue
        collapsed.append(c)
    if not collapsed:
        return []
    junk = sum(1 for c in collapsed if _norm(c.text) in _FILLER)
    if junk / len(collapsed) >= 0.5:
        return []
    return collapsed


def _speech_activity_fraction(audio: np.ndarray, frame: int = 1600, floor: float = 0.005) -> float:
    """Fraction of 0.1s frames whose RMS exceeds an energy floor. A near-dead mic
    (e.g. AirPods in A2DP) sits near zero with only sparse blips → very low fraction."""
    n = len(audio) // frame
    if n == 0:
        return 0.0
    f = audio[: n * frame].reshape(n, frame)
    frame_rms = np.sqrt((f ** 2).mean(axis=1))
    return float((frame_rms > floor).mean())


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _load_wav(path: str) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (left, right) float32 channels. Right is None for mono files."""
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        data = w.readframes(w.getnframes())
    a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if ch == 1:
        return a, None
    a = a.reshape(-1, 2)
    return np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0


def _transcribe_channel(
    audio: np.ndarray,
    speaker: str,
    model_repo: str,
    language: Optional[str],
    initial_prompt: Optional[str],
    on_status: Optional[Callable[[str], None]],
) -> tuple[list[TranscriptChunk], Optional[str]]:
    active = _speech_activity_fraction(audio)
    if _rms(audio) < _SILENCE_RMS or active < _MIN_ACTIVE_FRACTION:
        if on_status:
            on_status(f"{speaker}: no sustained speech (active={active:.0%}) — skipping")
        return [], None

    import mlx_whisper

    if on_status:
        on_status(f"Transcribing {speaker} channel...")
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_repo,
        language=None if language in (None, "auto") else language,
        initial_prompt=initial_prompt,        # biases jargon recognition
        condition_on_previous_text=False,     # avoids repetition/hallucination loops
    )
    detected = result.get("language")
    chunks = []
    for seg in result.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        chunks.append(
            TranscriptChunk(
                timestamp=_fmt_ts(seg.get("start", 0.0)),
                speaker=speaker,
                text=text,
                language=detected or "unknown",
                confidence=float(seg.get("avg_logprob", 0.0)),
                start=float(seg.get("start", 0.0)),
            )
        )
    chunks = _filter_hallucinations(chunks)
    if not chunks and on_status:
        on_status(f"{speaker}: no real speech (filler-only) — dropped")
    return chunks, detected


def transcribe_file(
    audio_path: str,
    model_repo: str,
    language: Optional[str] = None,
    initial_prompt: Optional[str] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> tuple[list[TranscriptChunk], str]:
    """Transcribe a recording (stereo or mono). Returns (chunks, detected_language).

    Chunks from both channels are merged in chronological order. initial_prompt is a
    domain glossary string that biases Whisper toward the meeting's vocabulary.
    """
    left, right = _load_wav(audio_path)

    if on_status:
        on_status("Running MLX Whisper (first run downloads the model)...")

    if right is None:
        # Mono fallback: single channel, generic speaker label.
        chunks, lang = _transcribe_channel(
            left, SPEAKER_MIC, model_repo, language, initial_prompt, on_status
        )
        return chunks, lang or (language or "unknown")

    sys_chunks, sys_lang = _transcribe_channel(
        left, SPEAKER_SYSTEM, model_repo, language, initial_prompt, on_status
    )
    mic_chunks, mic_lang = _transcribe_channel(
        right, SPEAKER_MIC, model_repo, language, initial_prompt, on_status
    )

    merged = sorted(sys_chunks + mic_chunks, key=lambda c: c.start)
    return merged, (mic_lang or sys_lang or (language or "unknown"))
