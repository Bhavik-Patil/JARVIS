"""Tests for CLI lifecycle and command handling."""
import pytest
import threading


def test_cli_shutdown_cleanup():
    """Verify TTS and STT cleanup execute in finally block."""
    from jarvis.cli.terminal import main
    from unittest.mock import MagicMock, patch

    mock_tts = MagicMock()
    mock_stt = MagicMock()

    with patch('jarvis.cli.terminal.load_config'), \
         patch('jarvis.cli.terminal.OllamaClient'), \
         patch('jarvis.cli.terminal.Assistant'), \
         patch('jarvis.cli.terminal.AudioManager'), \
         patch('jarvis.cli.terminal.setup_logging'), \
         patch('builtins.input', side_effect=KeyboardInterrupt), \
         patch('jarvis.cli.terminal.TTSService', return_value=mock_tts), \
         patch('jarvis.cli.terminal.STTService', return_value=mock_stt):

        main()

        # Both close and cleanup must be called in finally
        mock_tts.close.assert_called_once()
        mock_stt.cleanup.assert_called_once()


def test_cli_shutdown_cleanup_runs_stt_even_if_tts_close_raises():
    """stt.cleanup() must run even when tts.close() raises (nested try/finally)."""
    from jarvis.cli.terminal import main
    from unittest.mock import MagicMock, patch

    mock_tts = MagicMock()
    mock_tts.close.side_effect = RuntimeError("tts close boom")
    mock_stt = MagicMock()

    with patch('jarvis.cli.terminal.load_config'), \
         patch('jarvis.cli.terminal.OllamaClient'), \
         patch('jarvis.cli.terminal.Assistant'), \
         patch('jarvis.cli.terminal.AudioManager'), \
         patch('jarvis.cli.terminal.setup_logging'), \
         patch('builtins.input', side_effect=KeyboardInterrupt), \
         patch('jarvis.cli.terminal.TTSService', return_value=mock_tts), \
         patch('jarvis.cli.terminal.STTService', return_value=mock_stt):

        # The RuntimeError propagates out of main (no swallowing), but the
        # nested finally must still have run stt.cleanup().
        try:
            main()
        except RuntimeError:
            pass
        mock_tts.close.assert_called_once()
        mock_stt.cleanup.assert_called_once()


def test_cli_stop_command():
    """Verify /stop calls stop_current_speech."""
    from jarvis.cli.terminal import main
    from unittest.mock import MagicMock, patch, call

    mock_tts = MagicMock()
    input_sequence = ['/stop', '/exit']

    with patch('jarvis.cli.terminal.load_config'), \
         patch('jarvis.cli.terminal.OllamaClient'), \
         patch('jarvis.cli.terminal.Assistant'), \
         patch('jarvis.cli.terminal.AudioManager'), \
         patch('jarvis.cli.terminal.LanguageManager'), \
         patch('jarvis.cli.terminal.setup_logging'), \
         patch('builtins.input', side_effect=input_sequence), \
         patch('jarvis.cli.terminal.TTSService', return_value=mock_tts), \
         patch('jarvis.cli.terminal.STTService'):

        main()

        mock_tts.stop_current_speech.assert_called_once()


def test_stt_not_unloaded_after_listen():
    """Verify STT model persists during multiple /listen commands."""
    from jarvis.cli.terminal import main
    from unittest.mock import MagicMock, patch, PropertyMock

    mock_tts = MagicMock()
    mock_stt = MagicMock()
    mock_stt.model = "loaded_model"  # Simulate loaded model

    # Create a counter to track cleanup calls
    cleanup_count = [0]
    def track_cleanup():
        cleanup_count[0] += 1
    mock_stt.cleanup.side_effect = track_cleanup

    input_sequence = ['/listen', '/listen', '/exit']

    with patch('jarvis.cli.terminal.load_config'), \
         patch('jarvis.cli.terminal.OllamaClient'), \
         patch('jarvis.cli.terminal.Assistant'), \
         patch('jarvis.cli.terminal.AudioManager') as mock_audio_mgr, \
         patch('jarvis.cli.terminal.setup_logging'), \
         patch('builtins.input', side_effect=input_sequence), \
         patch('jarvis.cli.terminal.TTSService', return_value=mock_tts), \
         patch('jarvis.cli.terminal.STTService', return_value=mock_stt):

        # Mock the audio recording and transcription
        mock_audio_mgr.return_value.record.return_value = b"dummy_audio"
        mock_stt.transcribe.return_value = ("transcribed text", "en")

        main()

        # Cleanup should only be called at the end, not after each listen
        assert cleanup_count[0] == 1, "STT cleanup should not be called after each /listen"
        mock_stt.transcribe.assert_called()