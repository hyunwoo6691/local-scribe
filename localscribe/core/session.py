"""Session orchestrator — records the meeting to a WAV file.

Transcription/summarization happen after stop() in the CLI (record-then-batch),
not during the meeting. start() is cheap (just opens audio streams + a WAV file).
"""
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .models import SessionMeta, MeetingResult

MODE = "meeting"


class Session:
    def __init__(
        self,
        config: dict,
        on_status: Callable[[str], None],
        on_error: Callable[[Exception], None],
    ):
        self.config = config
        self.on_status = on_status
        self.on_error = on_error

        self._start_time: Optional[datetime] = None
        self._recorder = None

    def start(self):
        from .audio.capture import AudioCapture
        from .audio.recorder import AudioRecorder

        self._start_time = datetime.now()
        acfg = self.config["audio"]

        capturer = AudioCapture(
            helper_path=acfg["helper_path"],
            sample_rate=acfg["sample_rate"],
            chunk_seconds=acfg["chunk_seconds"],
            mic_device=acfg.get("mic_device", "default"),
        )

        rec_dir = Path(acfg["recordings_dir"]).expanduser()
        audio_path = rec_dir / self._start_time.strftime(f"%Y-%m-%d_%H-%M_{MODE}.wav")

        self._recorder = AudioRecorder(capturer, acfg["sample_rate"], audio_path)
        self._recorder.start(on_error=self.on_error)
        self.on_status(f"Recording to {audio_path}")

    def stop(self) -> MeetingResult:
        audio_path = self._recorder.stop() if self._recorder else None
        duration = self._recorder.duration_seconds if self._recorder else 0.0

        end_time = datetime.now()
        if not duration and self._start_time:
            duration = (end_time - self._start_time).total_seconds()

        meta = SessionMeta(
            start_time=self._start_time or datetime.now(),
            mode=MODE,
            language=self.config["transcription"]["language"],
            duration_seconds=int(duration),
        )
        return MeetingResult(
            meta=meta, transcript=[], summary="", raw_audio_path=audio_path
        )
