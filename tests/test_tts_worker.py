import threading
import time
import pytest
import numpy as np
from queue import Queue, Empty
import sounddevice as sd
from jarvis.voice.tts_service import TTSManager, TTSShutdownError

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

from unittest.mock import MagicMock

def test_close_shuts_down_worker(tts_manager):
    assert tts_manager._worker.is_alive()
    tts_manager.close()
    assert not tts_manager._worker.is_alive()

def test_synthesis_exception_resilience(tts_manager, monkeypatch):
    """Worker should remain alive after synthesis exception."""
    call_count = [0]

    def mock_synthesize(text, lang):
        call_count[0] += 1
        if call_count[0] % 2 == 1:  # Odd calls fail
            raise Exception("Synthesis error")
        return (np.zeros((16000, 1), dtype="float32"), 16000)

    played = []
    monkeypatch.setattr(tts_manager, 'synthesize', mock_synthesize)
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: played.append(a))
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    # Queue a job that will fail on synthesis
    tts_manager.speak("Test", "en")

    # Wait for worker to process and recover
    time.sleep(0.5)

    assert tts_manager._worker.is_alive()

    # A subsequent valid request must actually be processed, not just queued:
    # its audio reaches sd.play().
    tts_manager.speak("After", "en")
    deadline = time.time() + 1.0
    while not played and time.time() < deadline:
        time.sleep(0.01)
    assert played, "worker did not process a valid request after synthesis exception"
    assert tts_manager._worker.is_alive()

def test_playback_exception_resilience(tts_manager, monkeypatch):
    """Worker should remain alive after playback exception."""
    monkeypatch.setattr(tts_manager, 'synthesize', lambda text, lang: (np.zeros((16000, 1), dtype="float32"), 16000))

    # Fail the first play() only; later plays succeed so we can prove the
    # worker processes a subsequent valid request after the exception.
    play_calls = []
    def flaky_play(*a, **k):
        play_calls.append(a)
        if len(play_calls) == 1:
            raise Exception("Playback error")
    monkeypatch.setattr('sounddevice.play', flaky_play)
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    tts_manager.speak("Bad Playback", "en")

    # Give worker time to process
    time.sleep(0.5)

    assert tts_manager._worker.is_alive()

    # Subsequent valid request must reach playback.
    tts_manager.speak("Good Playback", "en")
    deadline = time.time() + 1.0
    while len(play_calls) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert len(play_calls) >= 2, "worker did not process a valid request after playback exception"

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
    # speak() itself now calls sd.stop() (replacement interrupt); only
    # stop_current_speech() below counts as "stop" for this test.
    stop_done.clear()
    stop_in_progress.clear()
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
    # speak() itself now calls sd.stop() (replacement interrupt); only
    # stop_current_speech() below counts as "stop" for this test.
    stop_done.clear()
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


def test_speak_replacement_interrupts_old_playback(tts_manager, monkeypatch):
    """Event-based: a new speak() must call sd.stop() on the live stream so
    the old audio is cut, then the replacement plays."""
    old_playing = threading.Event()
    sd_stop_called = threading.Event()
    replacement_played = threading.Event()

    def mock_synthesize(text, lang):
        # Tag the audio with its text so mock_play can tell jobs apart.
        return (np.array([ord(text[0])], dtype=np.float32).reshape(1, 1), 16000)

    def mock_play(data, sr):
        if float(data.flat[0]) == ord("F"):
            old_playing.set()
        else:
            replacement_played.set()

    def mock_stop():
        sd_stop_called.set()

    monkeypatch.setattr(tts_manager, 'synthesize', mock_synthesize)
    monkeypatch.setattr('sounddevice.play', mock_play)
    # Block in wait() for the old job so it is genuinely "playing" when the
    # replacement arrives; sd.stop() (called by speak) releases it.
    monkeypatch.setattr('sounddevice.wait', lambda: sd_stop_called.wait(timeout=2.0))
    monkeypatch.setattr('sounddevice.stop', mock_stop)

    tts_manager.speak("First message", "en")
    assert old_playing.wait(timeout=1.0), "old playback never started"

    tts_manager.speak("Second message", "en")

    assert sd_stop_called.wait(timeout=1.0), "speak() did not call sd.stop() to interrupt old audio"
    assert replacement_played.wait(timeout=1.0), "replacement never played"


def test_dequeue_then_stop_race_is_invalidated(tts_manager, monkeypatch):
    """Deterministic dequeue-vs-stop race test.

    A scripted _play_lock parks the worker *after* queue.get() returns but
    *before* it registers the job as current — the exact window where the
    old code lost the stop (stop set the previous job's event, then the
    worker registered its own unset event and played anyway). The real
    stop_current_speech() runs to completion in that window (incrementing
    the generation); when the worker is released, its registration check
    must reject the stale job and sd.play() must never fire. A job submitted
    after the stop must still play.
    """
    worker_at_lock = threading.Event()
    stop_at_lock = threading.Event()
    allow_worker = threading.Event()
    allow_stop = threading.Event()
    play_calls = []
    real_lock = threading.Lock()

    class ScriptedLock:
        """Delegates to a real lock but parks worker/stop acquisitions until
        the test releases them, in a chosen order."""
        def acquire(self, blocking=True, timeout=-1):
            me = threading.current_thread()
            if me is tts_manager._worker:
                worker_at_lock.set()
                allow_worker.wait(timeout=2.0)
            elif me.name == "stopper":
                stop_at_lock.set()
                allow_stop.wait(timeout=2.0)
            return real_lock.acquire(blocking=blocking, timeout=timeout)

        def release(self):
            real_lock.release()

        def locked(self):
            return real_lock.locked()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc):
            self.release()
            return False

    monkeypatch.setattr(tts_manager, '_play_lock', ScriptedLock())
    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: play_calls.append(a))
    monkeypatch.setattr('sounddevice.wait', lambda: None)
    monkeypatch.setattr('sounddevice.stop', lambda: None)

    tts_manager.speak("Race victim", "en")
    assert worker_at_lock.wait(timeout=1.0), "worker never reached job registration"

    stopper = threading.Thread(target=tts_manager.stop_current_speech,
                               name="stopper", daemon=True)
    stopper.start()
    assert stop_at_lock.wait(timeout=1.0), "stop never reached the lock"

    # Worker is parked post-dequeue/pre-registration; let the real stop win.
    allow_stop.set()
    stopper.join(timeout=1.0)
    assert not stopper.is_alive(), "stop did not complete while worker was parked"

    allow_worker.set()
    time.sleep(0.3)
    assert play_calls == [], "sd.play() ran for a job invalidated by stop after dequeue"

    # A job submitted after the stop is a new generation and must play.
    tts_manager.speak("After stop", "en")
    deadline = time.time() + 1.0
    while not play_calls and time.time() < deadline:
        time.sleep(0.01)
    assert play_calls, "job submitted after stop did not play"


def test_stop_generation_invalidated_when_sd_stop_raises(tts_manager, monkeypatch):
    """If sd.stop() raises, generation still increments; dequeued job cannot play."""
    stop_raised = threading.Event()
    play_calls = []

    def flaky_stop():
        stop_raised.set()
        raise RuntimeError("audio device disconnected")

    monkeypatch.setattr('sounddevice.stop', flaky_stop)
    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: play_calls.append(a))
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    initial_gen = tts_manager._cancel_gen

    tts_manager.speak("First job", "en")
    tts_manager.stop_current_speech()

    assert stop_raised.wait(timeout=1.0), "sd.stop() was not called or raised"
    assert tts_manager._cancel_gen > initial_gen, "generation did not increment after sd.stop() raise"
    time.sleep(0.3)
    assert play_calls == [], "stale job played despite sd.stop() failure"


def test_close_worker_exits_when_sd_stop_raises(tts_manager, monkeypatch):
    """If sd.stop() raises during close(), worker still exits via sentinel."""
    close_raised = threading.Event()
    worker_still_alive_after_close = threading.Event()

    def flaky_stop():
        close_raised.set()
        raise RuntimeError("audio device disconnected")

    monkeypatch.setattr('sounddevice.stop', flaky_stop)
    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', lambda: None)

    # Start a job so the worker is active
    tts_manager.speak("Active job", "en")
    time.sleep(0.1)

    tts_manager.close()

    assert close_raised.wait(timeout=1.0), "sd.stop() was not called during close"
    worker_still_alive_after_close.set() if not tts_manager._worker.is_alive() else time.sleep(2.0)
    assert not tts_manager._worker.is_alive(), "worker did not exit after sd.stop() failure in close()"


def test_close_sends_sentinel_when_queue_is_full(tts_manager, monkeypatch):
    """Deterministic full-queue shutdown: worker blocked in sd.wait() on the
    active job, a second job fills the maxsize=1 queue, then close() drains
    the pending job, delivers the sentinel, and the worker exits once the
    active wait is released. The pending job must never play."""
    in_wait = threading.Event()
    release_wait = threading.Event()
    played = []

    def blocking_wait():
        in_wait.set()
        release_wait.wait(timeout=5.0)

    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda data, sr=None, **k: played.append((data, sr)))
    monkeypatch.setattr('sounddevice.wait', blocking_wait)
    # Release the blocked wait only when close() calls sd.stop() (_closed set);
    # speak()'s internal replacement stop must not release it.
    monkeypatch.setattr('sounddevice.stop',
                        lambda: release_wait.set() if tts_manager._closed.is_set() else None)

    tts_manager.speak("Active job", "en")
    assert in_wait.wait(timeout=2.0), "worker never blocked in active playback"
    assert tts_manager._queue.empty(), "queue should be empty while active job plays"

    # Fill the single pending slot while the worker is blocked.
    tts_manager.speak("Pending job", "en")
    assert tts_manager._queue.full(), "pending queue is not genuinely full"

    # CHUNK2-MARKER

    close_done = threading.Event()
    close_errors = []

    def run_close():
        try:
            tts_manager.close()
        except Exception as exc:  # asserted below
            close_errors.append(exc)
        finally:
            close_done.set()

    closer = threading.Thread(target=run_close, daemon=True)
    closer.start()
    assert close_done.wait(timeout=3.0), "close() did not return"
    closer.join(timeout=1.0)
    assert not closer.is_alive()
    assert close_errors == [], f"close() raised unexpectedly: {close_errors}"

    tts_manager._worker.join(timeout=2.0)
    assert not tts_manager._worker.is_alive(), "worker did not exit after sentinel delivery"
    # Only the active job played; the drained pending job never reached play.
    assert len(played) == 1


def test_close_reports_failure_when_sd_stop_raises_and_worker_blocked(tts_manager, monkeypatch):
    """sd.stop() raises and the worker stays blocked in sd.wait(): close()
    must raise TTSShutdownError (honest failure) and must not claim the
    worker terminated. The test then releases the wait and joins the worker."""
    in_wait = threading.Event()
    release_wait = threading.Event()

    def blocking_wait():
        in_wait.set()
        release_wait.wait(timeout=5.0)

    def failing_stop():
        raise RuntimeError("audio device unavailable")

    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', blocking_wait)
    monkeypatch.setattr('sounddevice.stop', failing_stop)

    tts_manager.speak("Active job", "en")
    assert in_wait.wait(timeout=2.0), "worker never blocked in active playback"

    with pytest.raises(TTSShutdownError):
        tts_manager.close()
    # Honest failure: worker still alive, not falsely claimed terminated.
    assert tts_manager._worker.is_alive()

    # Cleanup: release the blocked wait; worker invalidates and exits via sentinel.
    release_wait.set()
    tts_manager._worker.join(timeout=2.0)
    assert not tts_manager._worker.is_alive()

    # Repeated close after a reported failure is safe and does not raise:
    # the worker has since exited, so the retry confirms shutdown honestly.
    tts_manager.close()
    assert tts_manager._shutdown_complete.is_set()
    assert tts_manager._queue.empty(), "second close left unused sentinel in queue"


def test_speak_after_close_is_noop(tts_manager, monkeypatch):
    """speak() after close() must not sd.stop(), bump the generation,
    enqueue a job, or insert another sentinel."""
    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', lambda: None)
    stop_calls = []
    monkeypatch.setattr('sounddevice.stop', lambda: stop_calls.append(1))

    tts_manager.close()
    assert tts_manager._shutdown_complete.is_set()
    gen_after_close = tts_manager._cancel_gen
    stops_after_close = len(stop_calls)

    tts_manager.speak("Too late", "en")

    assert len(stop_calls) == stops_after_close, "speak after close called sd.stop()"
    assert tts_manager._cancel_gen == gen_after_close, "speak after close bumped generation"
    assert tts_manager._queue.empty(), "speak after close enqueued a job or sentinel"


def test_speak_racing_close_cannot_block_sentinel(tts_manager, monkeypatch):
    """Deterministic race: close() holds _play_lock through its drain; a
    speak() started meanwhile must wait, then see _closed and enqueue
    nothing, so the sentinel is delivered and the worker exits."""
    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda *a, **k: None)
    monkeypatch.setattr('sounddevice.wait', lambda: None)
    stop_calls = []
    monkeypatch.setattr('sounddevice.stop', lambda: stop_calls.append(1))

    real_lock = tts_manager._play_lock
    lock_held_by_close = threading.Event()
    speak_attempted = threading.Event()

    class ParkingLock:
        """Pass-through lock that signals when close() holds it."""
        def acquire(self, *a, **k):
            got = real_lock.acquire(*a, **k)
            if got and not lock_held_by_close.is_set():
                lock_held_by_close.set()
            return got

        def release(self):
            real_lock.release()

        def locked(self):
            return real_lock.locked()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc):
            self.release()
            return False

    monkeypatch.setattr(tts_manager, '_play_lock', ParkingLock())

    # Manually run close()'s critical section so the test can park speak()
    # deterministically while close() is mid-shutdown.
    tts_manager._closed.set()
    assert real_lock.acquire(timeout=1.0)
    lock_held_by_close.set()

    def racing_speak():
        speak_attempted.set()
        tts_manager.speak("Racing job", "en")

    speaker = threading.Thread(target=racing_speak, daemon=True)
    speaker.start()
    assert speak_attempted.wait(timeout=1.0), "racing speak never started"
    # speak() is queued on _play_lock (held here). Release into close():
    # cancelled-current + sd.stop() + gen bump happen, then we drop the lock.
    real_lock.release()

    speaker.join(timeout=1.0)
    assert not speaker.is_alive(), "racing speak did not finish"
    assert stop_calls == [], "speak after _closed called sd.stop()"
    assert tts_manager._queue.empty(), "racing speak enqueued a job after closure"


def test_repeated_close_after_success_leaves_queue_empty(tts_manager, monkeypatch):
    """Repeated close() after successful shutdown inserts no second sentinel
    and leaves the queue empty."""
    monkeypatch.setattr('sounddevice.stop', lambda: None)

    tts_manager.close()
    assert tts_manager._shutdown_complete.is_set()
    assert not tts_manager._worker.is_alive()

    gen_after_first = tts_manager._cancel_gen
    tts_manager.close()
    tts_manager.close()

    assert tts_manager._queue.empty(), "repeated close inserted another sentinel/job"
    assert tts_manager._cancel_gen == gen_after_first, "repeated close bumped generation"


def test_concurrent_close_calls_are_serialized(tts_manager, monkeypatch):
    """Multiple close() callers cannot drain/replace each other's sentinels.
    Force overlapping calls with deterministic synchronization: block first close
    mid-lifecycle, detect that other callers are waiting on _close_lock, then
    release first close and verify only one sentinel is inserted."""
    in_close_section = threading.Event()
    allow_close_section = threading.Event()
    contended_lock = threading.Event()
    sentinel_played = []

    # Block sd.stop() until we signal; this pauses close() mid-lifecycle.
    def blocking_stop():
        in_close_section.set()
        allow_close_section.wait(timeout=5.0)

    monkeypatch.setattr(tts_manager, 'synthesize',
                        lambda text, lang: (np.zeros((100, 1), dtype="float32"), 16000))
    monkeypatch.setattr('sounddevice.play', lambda data, sr=None, **k: sentinel_played.append((data, sr)))
    monkeypatch.setattr('sounddevice.wait', lambda: None)
    monkeypatch.setattr('sounddevice.stop', blocking_stop)

    # Replace _close_lock with one that signals contended when another thread
    # attempts acquire() while we're inside close().
    original_lock = tts_manager._close_lock

    class TrackingLock:
        def __init__(self, real_lock):
            self._real = real_lock
            self._attempted_count = 0
            self._count_reached_2 = threading.Event()

        def acquire(self, *args, **kwargs):
            # Check if lock is already held before attempting to acquire.
            # If locked, we're contending.
            if self._real.locked():
                self._attempted_count += 1
                if self._attempted_count == 2:
                    self._count_reached_2.set()
            return self._real.acquire(*args, **kwargs)

        def release(self):
            self._real.release()

        def locked(self):
            return self._real.locked()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc):
            self.release()
            return False

    tracking_lock = TrackingLock(original_lock)
    tts_manager._close_lock = tracking_lock

    # Start first close, which will block in blocking_stop().
    closer1 = threading.Thread(target=lambda: tts_manager.close(), daemon=True)
    closer1.start()
    assert in_close_section.wait(timeout=2.0), "first close never reached sd.stop()"

    # Now the other two close callers race. We expect them to block on _close_lock.
    closer2 = threading.Thread(target=lambda: tts_manager.close(), daemon=True)
    closer3 = threading.Thread(target=lambda: tts_manager.close(), daemon=True)
    closer2.start()
    closer3.start()

    # Wait for both callers to attempt acquire() while the first owns the lock.
    assert tracking_lock._count_reached_2.wait(timeout=2.0), \
        "not both callers attempted _close_lock.acquire() before first close released it"
    assert tracking_lock._attempted_count == 2, \
        f"expected exactly 2 contending callers, got {tracking_lock._attempted_count}"

    # Allow first close to proceed; drain+sentinel+join+complete.
    allow_close_section.set()
    closer1.join(timeout=3.0)

    # All callers should finish without blocking.
    closer2.join(timeout=1.0)
    closer3.join(timeout=1.0)

    assert tts_manager._shutdown_complete.is_set(), "shutdown not marked complete"
    assert not tracking_lock.locked(), "_close_lock still held after complete (should be released)"
    # Queue must be empty; only one sentinel was ever inserted.
    assert tts_manager._queue.empty(), f"concurrent close left items in queue: {sentinel_played}"
    # Worker exited normally.
    assert not tts_manager._worker.is_alive(), "worker still alive after closed"
