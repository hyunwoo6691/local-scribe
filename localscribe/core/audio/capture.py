"""Audio capture — system audio (Swift ScreenCaptureKit helper) + microphone (sounddevice).

Both sources are streamed as raw PCM (16kHz, mono, int16 LE), buffered per-source,
then mixed into fixed-length float32 chunks and delivered via an on_chunk callback.
This is a core module: no print/rich. Errors propagate as exceptions or via on_error.
"""
import os
import signal
import subprocess
import threading
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

# Whisper/VAD expect float32 mono in [-1, 1]; int16 wire format maps by this factor.
_INT16_TO_FLOAT = 1.0 / 32768.0


def list_mic_devices() -> list[dict]:
    """Return available audio input (microphone) devices."""
    devices = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append({
                "index": i,
                "name": dev["name"],
                "channels": dev["max_input_channels"],
                "sample_rate": dev["default_samplerate"],
            })
    return devices


def find_mic_index(name: str) -> Optional[int]:
    """Find a mic device index by partial, case-insensitive name match."""
    if name == "default":
        return None
    for dev in list_mic_devices():
        if name.lower() in dev["name"].lower():
            return dev["index"]
    return None


class AudioCapture:
    """Capture system audio (Swift helper) and microphone (sounddevice) concurrently,
    mix the two streams, and deliver mixed float32 PCM chunks to on_chunk.
    """

    def __init__(
        self,
        helper_path: str,
        sample_rate: int = 16000,
        chunk_seconds: float = 3.0,
        mic_device: Optional[str] = None,
    ):
        self._helper_path = helper_path
        self._sample_rate = sample_rate
        self._block = max(1, sample_rate // 10)  # 0.1s read/emit granularity
        self._mic_index = find_mic_index(mic_device) if mic_device else None
        self._mic_native_sr: int = sample_rate  # set at start() from the device
        self._mic_resample: Optional[tuple[int, int]] = None  # (up, down) or None

        self._proc: Optional[subprocess.Popen] = None
        self._mic_stream: Optional[sd.InputStream] = None
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

        # Per-source float32 frame buffers, guarded by their locks.
        self._sys_buf = np.empty(0, dtype=np.float32)
        self._mic_buf = np.empty(0, dtype=np.float32)
        self._sys_lock = threading.Lock()
        self._mic_lock = threading.Lock()

        # Emits aligned (system_chunk, mic_chunk) float32 pairs of equal length.
        self._on_chunk: Optional[Callable[[np.ndarray, np.ndarray], None]] = None
        self._on_error: Optional[Callable[[Exception], None]] = None

    # ---- lifecycle -------------------------------------------------------

    def start(
        self,
        on_chunk: Callable[[np.ndarray, np.ndarray], None],
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        """Start capture. Aligned (system_chunk, mic_chunk) float32 pairs are
        delivered to on_chunk(system, mic) — same length, 16kHz, kept separate
        so they can be written as stereo and transcribed per-channel."""
        if not self.check_helper(self._helper_path):
            raise RuntimeError(
                f"Audio helper binary not found: {self._helper_path}. "
                f"Build it with: bash audio_helper/build.sh"
            )
        self._on_chunk = on_chunk
        self._on_error = on_error
        self._stop_event.clear()

        self._proc = subprocess.Popen(
            [self._helper_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        # Open the mic at its native rate (forcing 16kHz can yield silence on
        # devices that don't support it, e.g. AirPods at 24kHz) and resample.
        if self._mic_index is None:
            info = sd.query_devices(kind="input")
        else:
            info = sd.query_devices(self._mic_index)
        self._mic_native_sr = int(info["default_samplerate"])
        if self._mic_native_sr != self._sample_rate:
            from math import gcd
            g = gcd(self._sample_rate, self._mic_native_sr)
            self._mic_resample = (self._sample_rate // g, self._mic_native_sr // g)
        else:
            self._mic_resample = None

        self._mic_stream = sd.InputStream(
            samplerate=self._mic_native_sr,
            channels=1,
            dtype="float32",
            device=self._mic_index,
            callback=self._mic_callback,
        )
        self._mic_stream.start()

        self._spawn(self._system_reader, "system-reader")
        self._spawn(self._mixer_loop, "mixer")

    def stop(self) -> None:
        """Stop capture and terminate the Swift helper process."""
        self._stop_event.set()

        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None

        if self._proc is not None:
            try:
                self._proc.send_signal(signal.SIGINT)
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

        for t in self._threads:
            t.join(timeout=5)
        self._threads = []

    # ---- source readers --------------------------------------------------

    def _spawn(self, target: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _mic_callback(self, indata, frames, time_info, status) -> None:
        # sounddevice callback thread: append mono float32 frames, resampled to 16kHz.
        mono = indata[:, 0].copy()
        if self._mic_resample is not None:
            from scipy.signal import resample_poly
            up, down = self._mic_resample
            mono = resample_poly(mono, up, down).astype(np.float32)
        with self._mic_lock:
            self._mic_buf = np.concatenate((self._mic_buf, mono))

    def _system_reader(self) -> None:
        """Read raw int16 PCM from the Swift helper stdout into the system buffer."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        read_bytes = self._block * 2  # int16 = 2 bytes/frame; 0.1s blocks
        try:
            while not self._stop_event.is_set():
                data = proc.stdout.read(read_bytes)
                if not data:
                    break
                samples = np.frombuffer(data, dtype="<i2").astype(np.float32) * _INT16_TO_FLOAT
                with self._sys_lock:
                    self._sys_buf = np.concatenate((self._sys_buf, samples))
        except Exception as e:
            if not self._stop_event.is_set() and self._on_error:
                self._on_error(e)

    # ---- mixing ----------------------------------------------------------

    def _mixer_loop(self) -> None:
        # Emit the MIN common length of both streams in lock-step, keeping system
        # and mic aligned and separate. Taking from both equally never zero-pads
        # one source (which previously caused periodic chunk-length dropouts when
        # one stream was silent but still flowing).
        while not self._stop_event.is_set():
            with self._sys_lock:
                sys_len = len(self._sys_buf)
            with self._mic_lock:
                mic_len = len(self._mic_buf)

            m = min(sys_len, mic_len)
            if m < self._block:
                self._stop_event.wait(0.02)
                continue

            with self._sys_lock:
                sys_chunk = self._sys_buf[:m]
                self._sys_buf = self._sys_buf[m:]
            with self._mic_lock:
                mic_chunk = self._mic_buf[:m]
                self._mic_buf = self._mic_buf[m:]

            if self._on_chunk is not None:
                try:
                    self._on_chunk(sys_chunk, mic_chunk)
                except Exception as e:
                    if self._on_error:
                        self._on_error(e)

    # ---- static checks ---------------------------------------------------

    @staticmethod
    def check_helper(helper_path: str) -> bool:
        """Return True if the Swift helper binary exists and is executable."""
        return os.path.isfile(helper_path) and os.access(helper_path, os.X_OK)

    @staticmethod
    def check_permission(helper_path: str, timeout: float = 12.0) -> bool:
        """Verify Screen Recording permission by running the helper in --test mode."""
        if not AudioCapture.check_helper(helper_path):
            return False
        try:
            proc = subprocess.run(
                [helper_path, "--test"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False
        return proc.returncode == 0 and "RMS:" in proc.stdout

    @staticmethod
    def list_mic_devices() -> list[dict]:
        return list_mic_devices()
