from __future__ import annotations

import os
import tempfile
import time
from typing import Optional

import soundfile as sf
from piper import PiperVoice

PIPER_DIR = "C:/Project/JARVIS/data/models/piper"
EN_VOICE = os.path.join(PIPER_DIR, "en_US-libritts_r-medium.onnx")
HI_VOICE = os.path.join(PIPER_DIR, "hi_IN-rohan-medium.onnx")
MR_VOICE = os.path.join(PIPER_DIR, "mr_IN-google-medium.onnx")

VOICE_MAP = {
    "en": EN_VOICE,
    "hi": HI_VOICE,
    "mr": MR_VOICE,
}

log = __import__('logging').getLogger("jarvis.voice.tts_service")

class TTSManager:
    def __init__(self, config=None):
        self.config = config
        self.voices: dict[str, PiperVoice] = {}
        self.voice_paths = VOICE_MAP

    def check_voice(self, lang: str) -> bool:
        path = self.voice_paths.get(lang)
        if path is None or not os.path.exists(path):
            return False
        return True

    def _get_voice(self, lang: str) -> PiperVoice:
        """Load and cache voice for language."""
        if lang not in self.voices:
            path = self.voice_paths.get(lang)
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Voice model for language '{lang}' not found at {path}")
            log.info(f"Loading voice for '{lang}' from {path}")
            self.voices[lang] = PiperVoice.load(path)
        return self.voices[lang]

    def synthesize(self, text: str, lang: str) -> tuple[np.ndarray, int]:
        """Synthesize text to WAV and return (data, sample_rate)."""
        if not self.check_voice(lang):
            raise FileNotFoundError(f"Voice model for language '{lang}' not found at {self.voice_paths.get(lang)}")

        voice = self._get_voice(lang)
        import numpy as np

        import wave
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            output_path = tf.name

        try:
            log.info(f"Synthesizing [{lang}] {text!r} -> {output_path}")
            with wave.open(output_path, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file)
            data, sr = sf.read(output_path)
            return data, int(sr)
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    def speak(self, text: str, lang: str) -> None:
        try:
            data, sr = self.synthesize(text, lang)
            import sounddevice as sd
            sd.play(data, sr)
            sd.wait()
        except Exception as e:
            log.error(f"TTS failure: {e}")

def synthesize(text: str, lang: str, piper_dir: str = PIPER_DIR) -> tuple:
    """Standalone synthesis function for backward compatibility."""
    tts = TTSManager(type('Config', (), {'piper_dir': piper_dir})())
    return tts.synthesize(text, lang)

TTSService = TTSManager