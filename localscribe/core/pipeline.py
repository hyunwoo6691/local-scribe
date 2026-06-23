"""UI-independent post-recording pipeline.

Orchestrates transcription -> (diarization / speaker ID) -> summary -> note output.
Extracted from cli/main.py so the CLI and the GUI can share one code path. This
module never touches the console (no print/rich); it communicates via callbacks:
  on_status(msg)            — human-readable progress line. Messages may start with
                              a marker the UI can color: "✓" success, "✗" error,
                              "→" info/warning; otherwise a section header.
  on_progress(phase, pct)   — coarse progress (reserved for the GUI).
  on_request_attendees()    — optional; when diarizing without a known attendee list,
                              the caller can supply one interactively (CLI prompt).
"""
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .models import MeetingResult, TranscriptChunk


@dataclass
class MeetingInput:
    result: MeetingResult          # WAV path + meta
    config: dict
    title: Optional[str] = None
    attendees: Optional[list[str]] = None
    diarize: bool = True
    allow_cleanup: bool = True     # live recording = True (honors keep_recording);
                                   # imported existing file = False (preserve original)


@dataclass
class ProcessResult:
    result: MeetingResult
    txt_path: Optional[Path] = None
    note_path: Optional[Path] = None
    note_url: Optional[str] = None
    summary: str = ""
    speaker_segments: Optional[list[dict]] = None
    skipped_reason: Optional[str] = None


def _output_targets(config: dict) -> list[str]:
    """Selected output targets, defaulting to Obsidian (the always-complete path)."""
    targets = ((config.get("output", {}) or {}).get("targets")) or ["obsidian"]
    return [str(t).lower() for t in targets]


def build_meeting_from_file(path, config: dict) -> MeetingResult:
    """Build a MeetingResult for an existing recording (CLI --file / GUI Import).
    Meeting time comes from the filename's YYYY-MM-DD_HH-MM pattern, else the file's
    mtime. Tagged mode 'diarized' so it never overwrites a live-recorded note."""
    import re
    import wave
    from datetime import datetime
    from .models import SessionMeta

    p = Path(path).expanduser()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})", p.name)
    if m:
        y, mo, d, hh, mm = map(int, m.groups())
        start_time = datetime(y, mo, d, hh, mm)
    else:
        start_time = datetime.fromtimestamp(p.stat().st_mtime)

    with wave.open(str(p), "rb") as w:
        duration = int(w.getnframes() / w.getframerate())

    meta = SessionMeta(start_time=start_time, mode="diarized",
                       language=config["transcription"].get("language", "auto"),
                       duration_seconds=duration)
    return MeetingResult(meta=meta, transcript=[], summary="", raw_audio_path=str(p))


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _save_transcript_txt(result: MeetingResult, config: dict, title=None) -> Path:
    """Always save raw transcript as .txt regardless of API key availability."""
    from .output.obsidian_writer import note_basename
    ocfg = config["obsidian"]
    output_dir = Path(ocfg["vault_path"]).expanduser() / ocfg["meetings_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / (note_basename(result.meta, title) + "_transcript.txt")
    lines = [f"[{c.timestamp}] {c.speaker}: {c.text}" for c in result.transcript]
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    return txt_path


def _cleanup_recording(audio_path, acfg: dict, on_status: Callable[[str], None]):
    if audio_path and not acfg.get("keep_recording", True):
        try:
            os.remove(audio_path)
            on_status("→ Recording deleted (keep_recording: false).")
        except OSError:
            pass


def _apply_channel_speaker_names(transcript, config, attendees, on_status=lambda m: None):
    """Without diarization, label channels from config/attendees: 'Me' -> owner, and
    a single 'Remote' channel -> the lone non-owner attendee (if exactly one given)."""
    dcfg = config.get("diarization", {}) or {}
    owner = dcfg.get("owner_name") or None
    names = [a for a in (attendees or []) if a and a != owner]
    remote_name = names[0] if len(names) == 1 else None
    for c in transcript:
        if c.speaker == "Me" and owner:
            c.speaker = owner
        elif c.speaker == "Remote" and remote_name:
            c.speaker = remote_name
    if remote_name:
        on_status(f"→ labeled the remote speaker as {remote_name}")


def _run_diarization(audio_path, chunks, config, attendees, summarizer,
                     on_status: Callable[[str], None]):
    """Diarize + merge + (optional) speaker ID. Returns merged speaker segments
    (list of {speaker,start,end,text}) or None on any failure (graceful). The attendee
    count (± tolerance) constrains the expected number of speakers."""
    try:
        from .diarization import diarize, merge_transcript_with_diarization
    except Exception as e:
        on_status(f"→ diarization unavailable ({e}) — using channel labels")
        return None

    from .config import get_api_key
    dcfg = config.get("diarization", {}) or {}
    hf_token = dcfg.get("hf_token") or get_api_key("HUGGINGFACE_TOKEN", config.get("_source"))
    owner = dcfg.get("owner_name") or None

    # Expected speaker count from the entered attendee list ± tolerance.
    names = [a for a in (attendees or []) if a]
    min_spk = max_spk = None
    if names:
        tol = int(dcfg.get("speaker_tolerance", 2))
        n = len(names)
        min_spk, max_spk = max(1, n - tol), n + tol
        on_status(f"→ targeting {min_spk}–{max_spk} speakers (from {n} attendees ±{tol})")

    on_status("Separating speakers (diarization)...")
    try:
        diar = diarize(audio_path, hf_token,
                       on_status=lambda m: on_status(f"→ {m}"),
                       min_speakers=min_spk, max_speakers=max_spk)
        merged = merge_transcript_with_diarization(chunks, diar)
    except Exception as e:
        on_status(f"→ diarization error ({e}) — using channel labels")
        return None

    if not merged:
        return None

    # Optional LLM speaker identification when an attendee list is provided.
    if attendees and summarizer is not None:
        try:
            from .diarization import identify_speakers, apply_speaker_names
            mapping = identify_speakers(merged, attendees, summarizer, owner=owner)
            if mapping:
                on_status(f"✓ identified speakers: {mapping}")
                merged = apply_speaker_names(merged, mapping)
        except Exception as e:
            on_status(f"→ speaker identification skipped ({e})")

    # The recording owner is the "Me" channel — show their real name on their own turns.
    if owner:
        for s in merged:
            if s["speaker"] == "Me":
                s["speaker"] = owner
    return merged


def process_meeting(
    job: MeetingInput,
    on_status: Callable[[str], None] = lambda m: None,
    on_progress: Callable[[str, float], None] = lambda phase, pct: None,
    on_request_attendees: Optional[Callable[[], Optional[list[str]]]] = None,
) -> ProcessResult:
    """Transcribe the WAV, (optionally) diarize + identify speakers, summarize,
    write the Obsidian note. Existing behavior is preserved when diarize is False
    or diarization fails (falls back to channel labels). Partial outputs (the .txt
    transcript) are kept even when later steps are skipped or fail."""
    from .transcription.batch import transcribe_file
    from .summarization import make_summarizer, SummarizerUnavailable, load_rules
    from .output.obsidian_writer import ObsidianWriter

    result = job.result
    config = job.config
    attendees = job.attendees
    tcfg = config["transcription"]
    acfg = config["audio"]
    audio_path = result.raw_audio_path

    out = ProcessResult(result=result)

    on_status(f"✓ Recording: {audio_path} ({result.meta.duration_seconds}s)")

    # Guard: a silent recording makes Whisper hallucinate ("Thank you." repeated).
    import numpy as np
    with wave.open(audio_path, "rb") as w:
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    rms = float(np.sqrt(np.mean(samples ** 2))) / 32768.0 if len(samples) else 0.0
    if rms < 0.001:
        on_status(f"✗ Recording is essentially silent (RMS={rms:.5f}).")
        on_status("→ No audio captured — skipping transcription. "
                  "Run: ./meetingscribe-env/bin/python diag_audio.py")
        if job.allow_cleanup:
            _cleanup_recording(audio_path, acfg, on_status)
        out.skipped_reason = "silent"
        return out

    # Build the configured summarizer once (graceful: None when unavailable, e.g. a
    # missing API key). Used for both speaker identification and the summary.
    try:
        summarizer = make_summarizer(config)
        summarizer_error = None
    except SummarizerUnavailable as e:
        summarizer, summarizer_error = None, str(e)

    # Ask for attendees right after the meeting, before the long transcription/diarization,
    # so the count can constrain the expected number of speakers (people may join/leave,
    # so this is confirmed at the end, not before the meeting).
    if job.diarize and attendees is None and on_request_attendees is not None:
        attendees = on_request_attendees()

    on_status(f"Transcribing with MLX Whisper ({tcfg['model']})...")
    chunks, language = transcribe_file(
        audio_path, tcfg["model"], tcfg.get("language", "auto"),
        initial_prompt=tcfg.get("initial_prompt"),
        on_status=lambda m: on_status(f"→ {m}"),
    )
    result.transcript = chunks
    result.meta.language = language

    if not chunks:
        out.txt_path = _save_transcript_txt(result, config, job.title)
        on_status("→ No speech detected in the recording.")
        if job.allow_cleanup:
            _cleanup_recording(audio_path, acfg, on_status)
        out.skipped_reason = "no_speech"
        return out

    # Speaker diarization (graceful — None on failure → channel labels remain).
    merged = _run_diarization(audio_path, chunks, config, attendees, summarizer, on_status) \
        if job.diarize else None
    if merged:
        result.transcript = [
            TranscriptChunk(timestamp=_fmt_ts(s["start"]), speaker=s["speaker"],
                            text=s["text"], language=language, confidence=0.0, start=s["start"])
            for s in merged
        ]
    else:
        # No diarization (disabled, or pyannote unavailable e.g. in the .app): apply
        # simple channel naming. "Me" → owner; and if exactly one non-owner attendee was
        # given, the single "Remote" speaker → that attendee.
        _apply_channel_speaker_names(result.transcript, config, attendees, on_status)
    out.speaker_segments = merged

    txt_path = _save_transcript_txt(result, config, job.title)
    out.txt_path = txt_path
    on_status(f"✓ Transcript saved: {txt_path}")

    if summarizer is None:
        on_status(f"→ {summarizer_error or 'summarizer unavailable'} — skipping summary")
        if job.allow_cleanup:
            _cleanup_recording(audio_path, acfg, on_status)
        out.skipped_reason = "no_summarizer"
        return out

    scfg = config["summarization"]
    provider = (scfg.get("provider") or "claude")
    on_status(f"Generating summary with {provider} ({summarizer.model})...")
    rules = load_rules(scfg["rules_file"])
    try:
        result.summary = summarizer.summarize(result.transcript, result.meta.language, rules,
                                              result.meta.start_time)
        out.summary = result.summary
    except Exception as e:
        on_status(f"✗ Summary error ({provider}): {e}")
        on_status(f"→ Transcript saved to: {txt_path}")
        out.skipped_reason = f"summary_error: {e}"
        return out

    transcription_model = f"mlx-whisper/{tcfg['model']}"
    targets = _output_targets(config)

    if "obsidian" in targets:
        ocfg = config["obsidian"]
        writer = ObsidianWriter(ocfg["vault_path"], ocfg["meetings_dir"])
        md_path = writer.write(result, transcription_model, summarizer.model,
                               speaker_segments=merged, title=job.title)
        out.note_path = md_path
        on_status(f"✓ Meeting note saved: {md_path}")

    if "notion" in targets:
        try:
            from .output.notion_writer import NotionWriter
            nwriter = NotionWriter.from_config(config)
            url = nwriter.write(result, job.title, attendees, summarizer.model,
                                transcription_model, speaker_segments=merged)
            out.note_url = url
            on_status(f"✓ Notion page created: {url}")
        except Exception as e:
            on_status(f"→ Notion output skipped ({e})")

    if job.allow_cleanup:
        _cleanup_recording(audio_path, acfg, on_status)
    return out
