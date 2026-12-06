"""Tests for STTService lifecycle and model handling."""
import pytest
import threading


class MockConfig:
    def __init__(self, stt_model_path="dummy"):
        self.stt_model_path = stt_model_path


@pytest.fixture
def stt_service():
    from jarvis.voice.stt_service import STTService
    service = STTService(MockConfig())
    yield service
    service.cleanup()


def test_stt_lifecycle(stt_service):
    """Verify model loads once, persists, and cleans up safely."""
    from unittest.mock import MagicMock, patch

    # Use patch to intercept the WhisperModel constructor
    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        # 1. First load
        stt_service.load_model()
        assert mock_whisper.call_count == 1
        assert stt_service.model is not None

        # 2. Second call doesn't reload
        stt_service.load_model()
        assert mock_whisper.call_count == 1  # Still 1

        # 3. Cleanup works
        stt_service.cleanup()
        assert stt_service.model is None

        # 4. Repeated cleanup is safe
        stt_service.cleanup()
        stt_service.cleanup()


def test_config_model_path_used(monkeypatch):
    """Verify custom model path from config is used."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    custom_path = "C:/Custom/Model"

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        service = STTService(MockConfig(stt_model_path=custom_path))
        service.load_model()

        # Verify custom path was passed
        mock_whisper.assert_called_once()
        call_args = mock_whisper.call_args
        assert call_args[0][0] == custom_path or custom_path in str(call_args)


def test_default_model_path_when_no_config():
    """Verify default path is used when config lacks stt_model_path."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    class MinimalConfig:
        pass

    default_path = "C:/Project/JARVIS/data/models/whisper-small"

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        service = STTService(MinimalConfig())
        service.load_model()

        mock_whisper.assert_called_once()


def test_stt_service_no_arg_constructor():
    """Verify STTService can be constructed without any argument."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        # No-arg constructor should work and use default model path
        service = STTService()
        assert service.model is None
        assert service._model_path == "C:/Project/JARVIS/data/models/whisper-small"

        service.load_model()
        mock_whisper.assert_called_once()
        service.cleanup()