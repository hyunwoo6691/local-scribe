"""LLM-based speaker identification.

Given a speaker-labeled transcript and an attendee list, ask Claude to guess which
real person each anonymous SPEAKER label corresponds to, then relabel the transcript.
"""
import json
import re
from typing import Optional


def _fmt_ts(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def _anonymous_labels(transcript_with_speakers: list[dict]) -> list[str]:
    """Speaker labels that are anonymous diarization IDs (contain 'SPEAKER')."""
    seen = []
    for seg in transcript_with_speakers:
        spk = seg["speaker"]
        if "SPEAKER" in spk and spk not in seen:
            seen.append(spk)
    return seen


def identify_speakers(
    transcript_with_speakers: list[dict],
    attendees: list[str],
    summarizer,
    owner: str | None = None,
) -> dict:
    """Map anonymous SPEAKER labels to attendee names using the configured LLM.

    `summarizer` is any object with a `.complete(prompt)` method (see
    core.summarization.base.Summarizer) — Claude, Ollama, or OpenAI.

    Returns e.g. {"Remote_SPEAKER_00": "Yanning", "Remote_SPEAKER_01": "Emad"}.
    `owner` is the recording owner (the "Me" channel) — excluded from the candidate
    names, since the owner is on a separate track and is not a remote speaker.
    Labels Claude can't confidently identify are omitted (left as-is downstream).
    """
    labels = _anonymous_labels(transcript_with_speakers)
    candidates = [a for a in attendees if a and a != owner]
    if not labels or not candidates:
        return {}

    lines = "\n".join(
        f"[{_fmt_ts(seg['start'])}] {seg['speaker']}: {seg['text']}"
        for seg in transcript_with_speakers
    )
    attendee_list = ", ".join(candidates)
    label_list = ", ".join(labels)
    owner_note = (
        f"The meeting was recorded by {owner}, who is on a separate \"Me\" track and is "
        f"NOT one of these remote speakers — never assign \"{owner}\" to a label below.\n"
        if owner else
        "A speaker already labeled \"Me\" is the recorder — do NOT reassign it.\n"
    )

    prompt = (
        "You are identifying who each anonymous speaker is in a meeting transcript.\n\n"
        f"Candidate remote attendees: {attendee_list}\n"
        f"Anonymous speaker labels to identify: {label_list}\n"
        f"{owner_note}\n"
        "Use the content, self-introductions, names people are addressed by, roles, and "
        "speaking style to infer each anonymous label's real name.\n\n"
        "Transcript:\n"
        f"{lines}\n\n"
        "Respond with ONLY a JSON object mapping each anonymous label to a candidate name. "
        "If you cannot confidently identify a label, map it to null. Example:\n"
        '{"Remote_SPEAKER_00": "Yanning", "Remote_SPEAKER_01": null}\n'
        "JSON:"
    )

    try:
        raw = summarizer.complete(prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
    except Exception:
        return {}

    mapping = {}
    for label in labels:
        name = data.get(label)
        if isinstance(name, str) and name.strip() and name.strip() in candidates:
            mapping[label] = name.strip()
    return mapping


def apply_speaker_names(transcript_with_speakers: list[dict], mapping: dict) -> list[dict]:
    """Replace anonymous labels with real names per `mapping`; leave others unchanged."""
    out = []
    for seg in transcript_with_speakers:
        new = dict(seg)
        new["speaker"] = mapping.get(seg["speaker"], seg["speaker"])
        out.append(new)
    return out
