# Silence pyannote's noisy (non-fatal) torchcodec/FFmpeg load warning — we feed audio
# as in-memory tensors, so torchcodec is never used. Set before importing pyannote.
import warnings as _warnings
_warnings.filterwarnings("ignore", message="(?s).*torchcodec.*")
_warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote\..*")

from .realtime import RealtimeDiarizer
from .diarize import diarize, DiarizationSegment, DiarizationResult
from .merger import merge_transcript_with_diarization
from .identifier import identify_speakers, apply_speaker_names
