"""Tests for STTService lifecycle and model handling with faster-whisper backend."""
import pytest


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


def test_config_model_path_used():
    """Verify custom model path from config is used."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    custom_path = "C:/Custom/Model"

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        service = STTService(MockConfig(stt_model_path=custom_path))
        service.load_model()

        # Verify custom path was passed as first positional arg
        mock_whisper.assert_called_once()
        assert mock_whisper.call_args[0][0] == custom_path


def test_default_model_path_when_no_config():
    """Verify default path is used when config lacks stt_model_path."""
    from jarvis.voice.stt_service import MODEL_PATH, STTService
    from unittest.mock import MagicMock, patch

    class MinimalConfig:
        pass

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        service = STTService(MinimalConfig())
        service.load_model()

        mock_whisper.assert_called_once()
        assert mock_whisper.call_args[0][0] == MODEL_PATH


def test_stt_service_no_arg_constructor():
    """Verify STTService can be constructed without any argument."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_model = MagicMock()
        mock_whisper.return_value = mock_model

        service = STTService()
        service.load_model()
        assert mock_whisper.call_count == 1
        service.cleanup()


def test_transcribe_returns_text_and_language():
    """Verify transcribe returns tuple of (text, language)."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    # Create mock transcribe result (two segments exercise the join)
    seg1 = MagicMock()
    seg1.text = "Hello"
    seg2 = MagicMock()
    seg2.text = "world"
    mock_info = MagicMock()
    mock_info.language = "en"

    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([seg1, seg2], mock_info)

    config = MockConfig()
    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_whisper.return_value = mock_model
        service = STTService(config)
        service.load_model()

        text, lang = service.transcribe("dummy.wav", language="en")
        assert text == "Hello world"
        assert lang == "en"

        service.cleanup()


def test_detect_language():
    """Verify detect_language returns language code."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    mock_info = MagicMock()
    mock_info.language = "hi"

    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], mock_info)

    config = MockConfig()
    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_whisper.return_value = mock_model
        service = STTService(config)
        service.load_model()

        lang = service.detect_language("dummy.wav")
        assert lang == "hi"

        service.cleanup()


def test_cleanup_is_idempotent(stt_service):
    """Verify cleanup can be called multiple times safely."""
    from unittest.mock import MagicMock, patch

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_whisper.return_value = MagicMock()
        stt_service.load_model()
        assert stt_service.model is not None

        # Multiple cleanup calls should not raise
        for _ in range(3):
            stt_service.cleanup()
        assert stt_service.model is None


def test_transcribe_and_detect_lazy_load_model():
    """Verify transcribe() and detect_language() load the model on demand."""
    from jarvis.voice.stt_service import STTService
    from unittest.mock import MagicMock, patch

    seg = MagicMock()
    seg.text = "नमस्कार"
    info = MagicMock()
    info.language = "hi"
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([seg], info)

    with patch('jarvis.voice.stt_service.WhisperModel') as mock_whisper:
        mock_whisper.return_value = mock_model
        service = STTService(MockConfig())
        assert service.model is None

        # transcribe() must trigger the lazy load exactly once
        text, lang = service.transcribe("dummy.wav")
        assert (text, lang) == ("नमस्कार", "hi")
        mock_model.transcribe.assert_called_with(
            "dummy.wav", language=None, vad_filter=True
        )
        assert mock_whisper.call_count == 1
        assert mock_whisper.call_args[1] == {"device": "cpu", "compute_type": "int8"}

        # detect_language() reuses the loaded model (no second load)
        assert service.detect_language("dummy.wav") == "hi"
        assert mock_whisper.call_count == 1

        service.cleanup()
