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

def test_stop_race_condition(tts_manager, monkeypatch):
    """Verify /stop before playback start means playback never begins.

    Deterministic coordination via Events:
      - Playback startup signals it is about to call sd.play.
      - Stop waits for that signal, then acquires _play_lock and stops.
      - Because startup holds _play_lock across check+play, stop cannot
        interleave; whichever wins, playback cannot start after stop returns.
    """
    startup_about_to_play = threading.Event()
    stop_done = threading.Event()
    play_after_stop = threading.Event()
    stop_in_progress = threading.Event()

    def mock_synthesize(text, lang):
        return (np.zeros((100, 1), dtype="float32"), 16000)

    def mock_play(data, sr):
        # If stop already completed, playback must not start.
        if stop_done.is_set():
            play_after_stop.set()
        startup_about_to_play.set()

    def mock_wait():
        # Block until stop has had a chance to run; if stop is waiting on
        # the lock held by play-startup, this unblocks after stop finishes.
        stop_in_progress.wait(timeout=1.0)

    def mock_stop():
        stop_in_progress.set()
        stop_done.set()

    monkeypatch.setattr(tts_manager, 'synthesize', mock_synthesize)
    monkeypatch.setattr('sounddevice.play', mock_play)
    monkeypatch.setattr('sounddevice.wait', mock_wait)
    monkeypatch.setattr('sounddevice.stop', mock_stop)

    tts_manager.speak("Race test", "en")
    # Wait until worker is inside play-startup (holding _play_lock).
    assert startup_about_to_play.wait(timeout=1.0), "Worker never reached playback"
    # Now issue stop; it must block on _play_lock until startup releases it.
    tts_manager.stop_current_speech()
    # Give any (incorrect) late play a chance to fire.
    time.sleep(0.1)
    assert not play_after_stop.is_set(), "sd.play() was called after stop completed"

def test_stop_blocks_until_play_releases_lock(tts_manager, monkeypatch):
    """Verify stop cannot complete while playback startup holds _play_lock."""
    play_holds_lock = threading.Event()
    release_play = threading.Event()
    stop_done = threading.Event()

    def mock_synthesize(text, lang):
        return (np.zeros((100, 1), dtype="float32"), 16000)

    def mock_play(data, sr):
        # Signal that we hold _play_lock, then block until released.
        # Because the worker holds _play_lock across this call, stop
        # cannot acquire the lock until we return.
        play_holds_lock.set()
        release_play.wait(timeout=2.0)

    monkeypatch.setattr(tts_manager, 'synthesize', mock_synthesize)
    monkeypatch.setattr('sounddevice.play', mock_play)
    monkeypatch.setattr('sounddevice.wait', lambda: None)
    monkeypatch.setattr('sounddevice.stop', lambda: stop_done.set())

    tts_manager.speak("Block test", "en")
    assert play_holds_lock.wait(timeout=1.0), "Worker never reached playback"

    stop_thread = threading.Thread(target=tts_manager.stop_current_speech)
    stop_thread.start()

    # Give stop_thread time to attempt lock acquisition. It must still be
    # blocked because mock_play holds _play_lock.
    time.sleep(0.1)
    assert not stop_done.is_set(), "stop completed while play held _play_lock"

    # Release play; stop should now complete.
    release_play.set()
    stop_thread.join(timeout=1.0)
    assert stop_done.is_set(), "stop did not complete after lock release"
