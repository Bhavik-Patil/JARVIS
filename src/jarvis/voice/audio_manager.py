from __future__ import annotations

import os
import tempfile
import time
import wave
import numpy as np
import sounddevice as sd
import soundfile as sf

from ..config import load_config

log = __import__('logging').getLogger("jarvis.voice.audio_manager")

MODEL_PATH = "C:/Project/JARVIS/data/models/whisper-small"

class AudioManager:
    def __init__(self, sample_rate: int = 16000, max_record_seconds: int = 30, config=None):
        self.config = config or load_config()
        self.sample_rate = sample_rate
        self.max_record_seconds = max_record_seconds
        self.device_index: int | None = None
        self._device_initialized = False

    def init_device(self) -> None:
        try:
            devices = sd.query_devices()
            input_devs = [d for d in devices if d["max_input_channels"] > 0]
            if input_devs:
                self.device_index = input_devs[0]["index"]
                self._device_initialized = True
            else:
                log.warning("No input devices found")
        except Exception as e:
            log.error(f"Audio device init failed: {e}")

    def record(self, duration: float | None = None, filepath: str | None = None) -> str:
        if not self._device_initialized:
            self.init_device()

        duration = duration or self.max_record_seconds
        filepath = filepath or os.path.join(tempfile.gettempdir(), f"rec_{int(time.time()*1000)}.wav")
        sample_rate = self.sample_rate
        frames = int(duration * sample_rate)

        log.info(f"Recording {duration}s at {sample_rate}Hz (Ctrl+C to stop)")
        try:
            audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=self.device_index)
            sd.wait()
            sf.write(filepath, audio, sample_rate)
            return filepath
        except KeyboardInterrupt:
            sd.stop()
            log.info("Recording interrupted by user")
            raise
        except Exception as e:
            log.exception("Recording failed")
            raise

    def playback(self, filepath: str) -> None:
        try:
            data, sr = sf.read(filepath)
            sd.play(data, sr)
            sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            log.info("Playback interrupted by user")
        except Exception as e:
            log.exception("Playback failed")
            raise

    def play_audio(self, filepath: str) -> None:
        self.playback(filepath)

    def cleanup(self) -> None:
        sd.stop()
        self._device_initialized = False