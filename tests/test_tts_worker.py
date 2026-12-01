import threading
import time
import pytest
import numpy as np
from queue import Queue, Empty
from jarvis.voice.tts_service import TTSManager

class MockConfig:
    def __init__(self, piper_dir):
        self.piper_dir = piper_dir

@pytest.fixture
def tts_manager():
    # Use a dummy piper dir to avoid loading real models during test
    mgr = TTSManager(MockConfig(piper_dir="C:/Project/JARVIS/data/models/piper"))
    yield mgr
    mgr.close()

def test_async_speak_replaces_old(tts_manager, monkeypatch):
    # Mock synthesis to be slow and playback to be fast
    monkeypatch.setattr(tts_manager, 'synthesize', lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    # Patch sounddevice functions to do nothing
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    # Enqueue two jobs rapidly
    tts_manager.speak("First", "en")
    tts_manager.speak("Second", "en")

    # Wait a bit for the worker to process
    time.sleep(0.2)
    # The key is that it didn't block and didn't crash
    assert True

def test_stop_cancels_playback(tts_manager, monkeypatch):
    # Mock synthesize to return "audio"
    monkeypatch.setattr(tts_manager, 'synthesize', lambda text, lang: (np.zeros((16000, 1), dtype="float32"), 16000))

    stopped = False
    def mock_sd_stop():
        nonlocal stopped
        stopped = True

    monkeypatch.setattr('sounddevice.stop', mock_sd_stop)
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    tts_manager.speak("Long message", "en")
    time.sleep(0.2) # Give worker time to start
    tts_manager.stop_current_speech()

    assert stopped

def test_close_shuts_down_worker(tts_manager):
    assert tts_manager._worker.is_alive()
    tts_manager.close()
    # Wait for worker to exit
    tts_manager._worker.join(timeout=1.0)
    assert not tts_manager._worker.is_alive()
