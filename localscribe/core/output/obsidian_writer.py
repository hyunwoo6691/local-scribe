"""Obsidian markdown output writer — Phase 4."""
import re
from pathlib import Path
from datetime import datetime
from typing import Optional

from ..models import MeetingResult


def _mmss(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def slug(text: str) -> str:
    """Filesystem-safe slug from a title (keeps unicode letters incl. Korean)."""
    s = re.sub(r"[^\w\- ]", "", text or "", flags=re.UNICODE).strip()
    return re.sub(r"\s+", "-", s)[:60]


def note_basename(meta, title: Optional[str] = None) -> str:
    """Date-prefixed base filename; uses the title slug when given, else the mode tag."""
    dt = meta.start_time
    tail = slug(title) if title else ""
    return dt.strftime("%Y-%m-%d_%H-%M_") + (tail or meta.mode)


class ObsidianWriter:
    def __init__(self, vault_path: str, meetings_dir: str):
        self._vault = Path(vault_path).expanduser()
        self._meetings_dir = meetings_dir

    def write(
        self,
        result: MeetingResult,
        transcription_model: str,
        summary_model: str,
        speaker_segments: Optional[list[dict]] = None,
        title: Optional[str] = None,
    ) -> Path:
        output_dir = self._vault / self._meetings_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        dt = result.meta.start_time
        path = output_dir / (note_basename(result.meta, title) + ".md")
        heading = title or f"{dt.strftime('%Y-%m-%d')} Meeting"

        duration_min = result.meta.duration_seconds // 60
        frontmatter = (
            "---\n"
            f"date: {dt.strftime('%Y-%m-%d')}\n"
            f"time: {dt.strftime('%H:%M')}\n"
            f"duration: {duration_min}min\n"
            f"language: {result.meta.language}\n"
            f"meeting_type: {result.meta.mode}\n"
            f"model_transcription: {transcription_model}\n"
            f"model_summary: {summary_model}\n"
            "tags: [meeting]\n"
            "---\n\n"
        )

        if speaker_segments:
            transcript_section = "## Transcript\n" + "\n".join(
                f"**{s['speaker']}** [{_mmss(s['start'])} - {_mmss(s['end'])}]: {s['text']}"
                for s in speaker_segments
            )
        else:
            transcript_lines = "\n".join(
                f"[{c.timestamp}] {c.speaker}: {c.text}" for c in result.transcript
            )
            transcript_section = f"## Full Transcript\n{transcript_lines}"

        content = (
            f"{frontmatter}"
            f"# {heading}\n\n"
            f"## Summary\n{result.summary}\n\n"
            f"{transcript_section}\n"
        )

        path.write_text(content, encoding="utf-8")
        return path
