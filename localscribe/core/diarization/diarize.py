"""Batch speaker diarization on a finished stereo recording (pyannote.audio).

Recordings are stereo: left = system audio (remote participants), right = mic (you).
- zoom mode (system audio present): diarize the SYSTEM channel into Remote_SPEAKER_xx;
  the mic channel is a single speaker → labeled "Me".
- inperson mode (system channel ~silent, everyone is on the mic): diarize the MIC
  channel into SPEAKER_xx.

pyannote is imported lazily and wrapped in try/except so a missing install, missing
HF token, or model error degrades gracefully to channel-based labels (Me / Remote).
"""
import wave
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

_SR = 16000
_INPERSON_RATIO = 0.1  # system RMS < 0.1 * mic RMS → no remote audio → in-person
_PIPELINE = "pyannote/speaker-diarization-3.1"


@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str   # "Me" / "Remote_SPEAKER_00" / "SPEAKER_00" ...
    channel: str   # "mic" / "system"


@dataclass
class DiarizationResult:
    segments: list[DiarizationSegment] = field(default_factory=list)
    mode: str = "zoom"  # "zoom" or "inperson"


def _load_stereo(path: str) -> tuple[np.ndarray, Optional[np.ndarray], int]:
    """Return (left, right, sample_rate). right is None for a mono file."""
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch == 1:
        return a, None, sr
    a = a.reshape(-1, 2)
    return np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1]), sr


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0


def _run_pyannote(
    audio: np.ndarray,
    sr: int,
    channel: str,
    prefix: str,
    hf_token: Optional[str],
    on_status: Optional[Callable[[str], None]],
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> list[DiarizationSegment]:
    """Diarize a mono channel. Returns [] on any failure (graceful fallback)."""
    if not hf_token:
        if on_status:
            on_status("diarization: no HF token — falling back to channel labels")
        return []
    try:
        import torch
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(_PIPELINE, token=hf_token)  # pyannote 4.x
        except TypeError:
            pipeline = Pipeline.from_pretrained(_PIPELINE, use_auth_token=hf_token)  # 3.x
        if pipeline is None:
            raise RuntimeError(
                f"Pipeline.from_pretrained returned None — accept the model terms "
                f"for {_PIPELINE} on huggingface.co with this token."
            )
        if torch.backends.mps.is_available():
            try:
                pipeline.to(torch.device("mps"))
            except Exception:
                pass  # some pyannote ops fall back to CPU; not fatal

        waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, T)
        bounds = {}
        if min_speakers:
            bounds["min_speakers"] = int(min_speakers)
        if max_speakers:
            bounds["max_speakers"] = int(max_speakers)
        if on_status:
            hint = f" (expecting {bounds})" if bounds else ""
            on_status(f"diarizing {channel} channel with pyannote{hint}...")
        output = pipeline({"waveform": waveform, "sample_rate": sr}, **bounds)

        # pyannote 4.x returns DiarizeOutput; 3.x returns an Annotation directly.
        annotation = getattr(output, "exclusive_speaker_diarization", output)

        segs: list[DiarizationSegment] = []
        for turn, _, label in annotation.itertracks(yield_label=True):
            segs.append(DiarizationSegment(
                start=float(turn.start), end=float(turn.end),
                speaker=f"{prefix}{label}", channel=channel,
            ))
        return segs
    except Exception as e:
        if on_status:
            on_status(f"diarization failed ({channel}): {e} — falling back to channel labels")
        return []


def diarize(
    wav_path: str,
    hf_token: Optional[str] = None,
    on_status: Optional[Callable[[str], None]] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> DiarizationResult:
    """Diarize a stereo recording. Always returns a result (channel labels on failure).

    min/max_speakers constrain the expected speaker count on the diarized channel
    (derived from the attendee list ± tolerance by the caller)."""
    left, right, sr = _load_stereo(wav_path)

    if right is None:
        # Mono fallback: treat whole file as the mic channel.
        segs = _run_pyannote(left, sr, "mic", "", hf_token, on_status, min_speakers, max_speakers)
        return DiarizationResult(segments=segs, mode="inperson")

    rms_l, rms_r = _rms(left), _rms(right)
    mode = "inperson" if rms_r > 0 and rms_l < _INPERSON_RATIO * rms_r else "zoom"
    if on_status:
        on_status(f"diarization mode={mode} (system RMS={rms_l:.4f}, mic RMS={rms_r:.4f})")

    segments: list[DiarizationSegment] = []
    if mode == "inperson":
        # Everyone is on the mic; diarize it. System channel is silent → ignore.
        segments += _run_pyannote(right, sr, "mic", "", hf_token, on_status, min_speakers, max_speakers)
    else:
        # zoom: remote participants on system channel; mic is a single speaker (Me).
        segments += _run_pyannote(left, sr, "system", "Remote_", hf_token, on_status,
                                  min_speakers, max_speakers)
        dur_r = len(right) / sr
        segments.append(DiarizationSegment(0.0, dur_r, "Me", "mic"))

    return DiarizationResult(segments=segments, mode=mode)
