from __future__ import annotations

import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name: str = os.getenv("MODEL_NAME", "qwen3.5:4b")
    request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "30"))
    max_history: int = int(os.getenv("MAX_HISTORY", "20"))
    context_window: int = int(os.getenv("CONTEXT_WINDOW", "8192"))

    # Voice Config
    models_dir: str = os.getenv("MODELS_DIR", os.path.join(os.getcwd(), "data", "models"))
    stt_model_path: str = os.path.join(os.getenv("MODELS_DIR", os.path.join(os.getcwd(), "data", "models")), "whisper-small")
    piper_dir: str = os.path.join(os.getenv("MODELS_DIR", os.path.join(os.getcwd(), "data", "models")), "piper")
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))
    max_record_seconds: int = int(os.getenv("MAX_RECORD_SECONDS", "30"))
    voice_enabled: bool = os.getenv("VOICE_ENABLED", "True").lower() == "true"
    default_language: str = os.getenv("DEFAULT_LANGUAGE", "auto")  # en, hi, mr, auto

    def validate(self) -> None:
        if not self.ollama_base_url.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_BASE_URL must be an HTTP(S) URL")
        if not self.model_name:
            raise ValueError("MODEL_NAME must not be empty")
        if self.request_timeout <= 0:
            raise ValueError("REQUEST_TIMEOUT must be positive")
        if self.max_history < 2:
            raise ValueError("MAX_HISTORY must be at least 2")
        if self.context_window <= 0:
            raise ValueError("CONTEXT_WINDOW must be positive")

def load_config() -> Config:
    cfg = Config()
    cfg.validate()
    return cfg
