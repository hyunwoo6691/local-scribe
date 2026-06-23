"""Merge Whisper transcript segments with diarization speaker turns.

Each transcript chunk is assigned the speaker whose diarization turn overlaps it most,
restricted to the chunk's own channel (a "Remote" chunk maps to system-channel turns,
a "Me" chunk to mic-channel turns). Consecutive same-speaker segments are coalesced.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import TranscriptChunk
    from .diarize import DiarizationResult, DiarizationSegment

# Estimated duration when a chunk has no following chunk to bound its end time.
_TAIL_SECONDS = 4.0


def _chunk_channel(chunk, mode: str) -> str:
    """Which diarization channel a transcript chunk belongs to."""
    if mode == "inperson":
        return "mic"  # everyone is on the mic channel
    return "mic" if chunk.speaker == "Me" else "system"


def _best_overlap_speaker(start: float, end: float, segments: list) -> str | None:
    best_speaker, best_overlap = None, 0.0
    for s in segments:
        overlap = min(end, s.end) - max(start, s.start)
        if overlap > best_overlap:
            best_overlap, best_speaker = overlap, s.speaker
    return best_speaker


def merge_transcript_with_diarization(
    transcript: list["TranscriptChunk"],
    diarization: "DiarizationResult",
) -> list[dict]:
    """Return [{"speaker", "start", "end", "text"}] ordered by time, speaker-coalesced."""
    if not transcript:
        return []

    chunks = sorted(transcript, key=lambda c: c.start)
    sys_segs = [s for s in diarization.segments if s.channel == "system"]
    mic_segs = [s for s in diarization.segments if s.channel == "mic"]

    labeled: list[dict] = []
    for i, c in enumerate(chunks):
        start = float(c.start)
        end = float(chunks[i + 1].start) if i + 1 < len(chunks) else start + _TAIL_SECONDS
        if end <= start:
            end = start + _TAIL_SECONDS

        pool = mic_segs if _chunk_channel(c, diarization.mode) == "mic" else sys_segs
        speaker = _best_overlap_speaker(start, end, pool) or c.speaker
        labeled.append({"speaker": speaker, "start": start, "end": end, "text": c.text})

    # Coalesce consecutive segments from the same speaker.
    merged: list[dict] = []
    for seg in labeled:
        if merged and merged[-1]["speaker"] == seg["speaker"]:
            merged[-1]["end"] = seg["end"]
            merged[-1]["text"] = (merged[-1]["text"].rstrip() + " " + seg["text"].lstrip()).strip()
        else:
            merged.append(dict(seg))
    return merged
