from __future__ import annotations

import time
from typing import Optional

from faster_whisper import WhisperModel

from ..config import load_config

log = __import__('logging').getLogger("jarvis.voice.stt_service")

MODEL_PATH = "C:/Project/JARVIS/data/models/whisper-small"


class STTService:
    """Speech-to-Text service using faster-whisper backend.

    Configuration:
        - stt_model_path: Path to Faster-Whisper model (default: data/models/whisper-small)

    Supports transcription with automatic language detection for 100+ languages.
    """

    def __init__(self, config=None):
        self.config = config or load_config()
        self._model: Optional[WhisperModel] = None
        self._device = "cpu"
        self._compute_type = "int8"
        # Get model path from config, fall back to default
        model_path = getattr(self.config, "stt_model_path", MODEL_PATH)
        self._model_path = model_path

    @property
    def model(self) -> Optional[WhisperModel]:
        return self._model

    @model.setter
    def model(self, value: Optional[WhisperModel]) -> None:
        self._model = value

    def load_model(self) -> None:
        if self._model is not None:
            return
        log.info("Loading faster-whisper-small model...")
        start = time.time()
        self._model = WhisperModel(self._model_path, device=self._device, compute_type=self._compute_type)
        log.info(f"Model loaded in {time.time()-start:.2f}s")

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> tuple[str, str]:
        if self._model is None:
            self.load_model()

        segments, info = self._model.transcribe(audio_path, language=language, vad_filter=True)
        text = " ".join(seg.text for seg in segments)
        detected = info.language
        log.info(f"Transcribed: {text!r} (lang={detected})")
        return text, detected

    def detect_language(self, audio_path: str) -> str:
        if self._model is None:
            self.load_model()

        _, info = self._model.transcribe(audio_path, language=None, task="language")
        return info.language

    def cleanup(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            log.info("STT model freed")
