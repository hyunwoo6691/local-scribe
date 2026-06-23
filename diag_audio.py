"""Audio source diagnostic — tests system audio and mic SEPARATELY.

Run while you (a) play some Zoom/YouTube audio AND (b) speak out loud:
    ./localscribe-env/bin/python diag_audio.py
Reports RMS for each source so we can see which one is silent.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "localscribe"))
from core.audio.capture import list_mic_devices, find_mic_index  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
acfg = cfg["audio"]
sr = acfg["sample_rate"]
mic_name = acfg.get("mic_device", "default")
helper = acfg["helper_path"]
if not os.path.isabs(helper):
    helper = str(ROOT / helper)

SECONDS = 5


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0


print("=== Host app (which app needs Microphone permission) ===")
print(f"TERM_PROGRAM = {os.environ.get('TERM_PROGRAM', '?')!r}  "
      f"(this is the app to enable in Privacy & Security → Microphone)")

print("\n=== Mic device resolution ===")
print(f"config mic_device = {mic_name!r}")
_def_in = sd.query_devices(kind="input")
print(f"OS default input device = {_def_in['name']!r} "
      f"(sr={_def_in['default_samplerate']:.0f})  <- this is what 'default' uses")
idx = find_mic_index(mic_name)
names = {d["index"]: d["name"] for d in list_mic_devices()}
if idx is None:
    default_in = sd.query_devices(kind="input")["name"]
    print(f"  NOT matched -> falling back to system default input: {default_in!r}")
else:
    print(f"  matched -> index {idx}: {names.get(idx)!r}")

print(f"\n=== SYSTEM AUDIO ({SECONDS}s) — play some audio now ===")
proc = subprocess.Popen([helper], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
time.sleep(SECONDS)
proc.send_signal(__import__("signal").SIGINT)
raw = proc.stdout.read()
proc.wait(timeout=5)
sysa = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
print(f"  samples={len(sysa)}  RMS={rms(sysa):.5f}  peak={np.max(np.abs(sysa)) if len(sysa) else 0:.4f}")
print("  -> " + ("SIGNAL OK" if rms(sysa) > 0.001 else "SILENT (nothing playing, or output not captured)"))

def mic_test(label, device, samplerate):
    print(f"\n=== MIC [{label}] device={device} sr={samplerate} ({SECONDS}s) — speak now ===")
    try:
        rec = sd.rec(int(SECONDS * samplerate), samplerate=samplerate,
                     channels=1, dtype="float32", device=device)
        sd.wait()
    except Exception as e:
        print(f"  ERROR opening stream: {e}")
        return
    mic = rec.flatten()
    r = rms(mic)
    print(f"  samples={len(mic)}  RMS={r:.5f}  peak={np.max(np.abs(mic)):.4f}")
    print("  -> " + ("SIGNAL OK" if r > 0.001 else "SILENT"))


native_sr = int(sd.query_devices(idx if idx is not None else sd.default.device[0])["default_samplerate"])
mic_test("named device, 16kHz", idx, sr)
mic_test("DEFAULT device, 16kHz (what the recorder uses)", None, sr)
mic_test("DEFAULT device, native rate", None, native_sr)
