"""Speaker identification — Phase 5 stub."""


class SpeakerIdentifier:
    """
    Phase 5: speaker identification via SpeechBrain ECAPA-TDNN embeddings.
    Enable by setting diarization.speaker_id.enabled: true in config.yaml.
    """

    def __init__(self, profiles_dir: str, threshold: float = 0.75):
        raise NotImplementedError(
            "Speaker identification (Phase 5) is not yet implemented. "
            "Set diarization.speaker_id.enabled: false in config.yaml."
        )
