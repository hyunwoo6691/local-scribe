"""pyannote speaker diarization — Phase 2."""
import numpy as np
from typing import Optional


# Session-scoped speaker label map: "SPEAKER_00" → "Speaker_A" etc.
# Keys are raw pyannote labels; values are normalized labels.
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class RealtimeDiarizer:
    """Per-chunk speaker diarization using pyannote/speaker-diarization-3.1."""

    def __init__(
        self,
        hf_token: str,
        min_speakers: int = 2,
        max_speakers: int = 6,
    ):
        if not hf_token:
            raise RuntimeError(
                "HUGGINGFACE_TOKEN is required for speaker diarization. "
                "Set it in your .env file or environment."
            )
        self._hf_token = hf_token
        self._min_speakers = min_speakers
        self._max_speakers = max_speakers
        self._pipeline = None
        self._label_map: dict[str, str] = {}

    def _load(self):
        if self._pipeline is None:
            from pyannote.audio import Pipeline
            import torch
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self._hf_token,
            )
            self._pipeline.to(torch.device("cpu"))

    def diarize(self, audio: np.ndarray, sample_rate: int) -> list[dict]:
        """
        Diarize a float32 mono audio chunk.
        Returns list of {speaker, start, end} with normalized speaker labels.
        """
        self._load()
        import torch
        waveform = torch.from_numpy(audio).unsqueeze(0).float()
        result = self._pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            min_speakers=self._min_speakers,
            max_speakers=self._max_speakers,
        )
        # pyannote 4.x returns DiarizeOutput; use exclusive (non-overlapping) turns for transcription alignment
        annotation = getattr(result, "exclusive_speaker_diarization", result)
        turns = []
        for turn, _, raw_speaker in annotation.itertracks(yield_label=True):
            turns.append({
                "speaker": self._normalize(raw_speaker),
                "start": turn.start,
                "end": turn.end,
            })
        return turns

    def assign_speaker(
        self, seg_start: float, seg_end: float, turns: list[dict]
    ) -> str:
        """Return the speaker with the greatest overlap with [seg_start, seg_end]."""
        best, best_overlap = None, 0.0
        for t in turns:
            overlap = min(seg_end, t["end"]) - max(seg_start, t["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best = t["speaker"]
        return best if best is not None else "Speaker_A"

    def _normalize(self, raw: str) -> str:
        """Map raw pyannote label (SPEAKER_00 etc.) to Speaker_A, Speaker_B…"""
        if raw not in self._label_map:
            idx = len(self._label_map)
            letter = _ALPHABET[idx % len(_ALPHABET)]
            self._label_map[raw] = f"Speaker_{letter}"
        return self._label_map[raw]
