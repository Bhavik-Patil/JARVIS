from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel

from ..config import load_config

log = __import__('logging').getLogger("jarvis.voice.stt_service")

MODEL_PATH = "C:/Project/JARVIS/data/models/whisper-small"

class STTService:
    def __init__(self, config=None):
        self.config = config
        self.model: Optional[WhisperModel] = None
        self._device = "cpu"
        self._compute_type = "int8"
        # Get model path from config, fall back to default
        model_path = getattr(config, "stt_model_path", MODEL_PATH) if config else MODEL_PATH
        self._model_path = model_path

    def load_model(self) -> None:
        if self.model is not None:
            return
        log.info("Loading faster-whisper-small model...")
        start = time.time()
        self.model = WhisperModel(self._model_path, device=self._device, compute_type=self._compute_type)
        log.info(f"Model loaded in {time.time()-start:.2f}s")

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> tuple[str, str]:
        if self.model is None:
            self.load_model()

        segments, info = self.model.transcribe(audio_path, language=language, vad_filter=True)
        text = " ".join(seg.text for seg in segments)
        detected = info.language
        log.info(f"Transcribed: {text!r} (lang={detected})")
        return text, detected

    def detect_language(self, audio_path: str) -> str:
        if self.model is None:
            self.load_model()

        _, info = self.model.transcribe(audio_path, language=None, task="language")
        return info.language

    def cleanup(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            log.info("STT model freed")
