"""Record mixed system+mic audio to a WAV file during a meeting.

No transcription happens while recording — just cheap disk writes. The full
recording is transcribed once at stop. Core module: errors propagate via on_error.
"""
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .capture import AudioCapture


class AudioRecorder:
    """Wraps AudioCapture and writes a 16-bit STEREO WAV: left=system, right=mic.

    Keeping the two sources on separate channels lets the transcriber process each
    independently (clean handling of overlapping speech + speaker attribution).
    """

    def __init__(self, capturer: AudioCapture, sample_rate: int, output_path: Path):
        self._capturer = capturer
        self._sample_rate = sample_rate
        self._path = Path(output_path)
        self._wav: Optional[wave.Wave_write] = None
        self._frames_written = 0

    def start(self, on_error: Optional[Callable[[Exception], None]] = None) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._wav = wave.open(str(self._path), "wb")
        self._wav.setnchannels(2)  # L=system, R=mic
        self._wav.setsampwidth(2)  # int16
        self._wav.setframerate(self._sample_rate)
        self._capturer.start(on_chunk=self._write_chunk, on_error=on_error)

    def _write_chunk(self, system: np.ndarray, mic: np.ndarray) -> None:
        # system/mic are equal-length float32 in [-1, 1]. Interleave into stereo
        # int16 LE. Only the mixer thread calls this; stop() joins it before close.
        if self._wav is None:
            return
        stereo = np.empty((len(system), 2), dtype="<i2")
        stereo[:, 0] = np.clip(system * 32767.0, -32768, 32767).astype("<i2")
        stereo[:, 1] = np.clip(mic * 32767.0, -32768, 32767).astype("<i2")
        self._wav.writeframes(stereo.tobytes())
        self._frames_written += len(system)

    def stop(self) -> str:
        """Stop capture, finalize the WAV, return its path."""
        self._capturer.stop()
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        return str(self._path)

    @property
    def duration_seconds(self) -> float:
        return self._frames_written / self._sample_rate if self._sample_rate else 0.0
