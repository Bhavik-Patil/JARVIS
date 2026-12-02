from __future__ import annotations

import os
import re
import tempfile
import threading
import time
import wave
from queue import Queue, Empty, Full
from typing import Optional

import numpy as np
import sounddevice as sd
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


def clean_for_tts(text: str) -> str:
    """Remove Markdown formatting from text while preserving content."""
    if not text or text.isspace():
        return ""

    result = text

    # 1. Fenced code blocks
    result = re.sub(r"```.*?```", "I've included a code example on screen.", result, flags=re.DOTALL)
    result = re.sub(r"~~~.*?~~~", "I've included a code example on screen.", result, flags=re.DOTALL)

    # 2. Inline code
    result = re.sub(r"`([^`]+)`", r"\1", result)

    # 3. Images
    result = re.sub(r"!\[([^\]]*)\]\([^\)]*\)", r"\1", result)

    # 4. Links
    result = re.sub(r"\[([^\]]*)\]\([^\)]*\)", r"\1", result)

    # 5. Bare URLs
    result = re.sub(r"""https?://[^\s<>`"']+""", "", result)

    # 6. Tables → sentences
    # Match lines starting and containing pipes
    lines = result.split('\n')
    result_lines = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        # Check if this looks like a table row (starts with |)
        if (ln.strip().startswith('|') and '|' in ln.strip()):
            # Collect the table block
            table_lines = [ln]
            j = i + 1
            # Keep collecting as long as lines are table-like
            while j < len(lines) and (lines[j].strip().startswith('|') and '|' in lines[j].strip()):
                table_lines.append(lines[j])
                j += 1

            # Look for a separator row
            has_separator = any('---' in t or '::' in t for t in table_lines)

            # Need header, separator, and at least one data row
            if has_separator and len(table_lines) >= 3:
                # Process the table - header is table_lines[0], separator is table_lines[1]
                header_cells = [c.strip() for c in table_lines[0].strip('|').split('|') if c.strip()]
                row_sentences = []
                for tbl_ln in table_lines[2:]:
                    # Skip separator row if it was collected (which it should have been if we found it)
                    if '---' in tbl_ln or '::' in tbl_ln:
                        continue
                    cells = [c.strip() for c in tbl_ln.strip('|').split('|') if c.strip()]
                    pairs = []
                    for idx in range(min(len(header_cells), len(cells))):
                        pairs.append(f"{header_cells[idx]}: {cells[idx]}")
                    if pairs:
                        row_sentences.append(", ".join(pairs) + ".")
                result_lines.append(" ".join(row_sentences))
                i = j
                continue
            else:
                result_lines.append(ln)
                i += 1
        else:
            result_lines.append(ln)
            i += 1
    result = '\n'.join(result_lines)


    # Clean up excessive whitespace
    result = re.sub(r"\s{2,}", " ", result).strip()

    # 7-10. Headings, blockquotes, lists
    result = re.sub(r"^#{1,6}\s+", "", result, flags=re.MULTILINE)
    result = re.sub(r"^>\s+", "", result, flags=re.MULTILINE)
    result = re.sub(r"^[\*\-+]+\s+", "", result, flags=re.MULTILINE)
    result = re.sub(r"^\d+\.\s+", "", result, flags=re.MULTILINE)

    # 11. Horizontal rules
    result = re.sub(r"^[\*\-=_]{3,}.*$", "", result, flags=re.MULTILINE)

    # 12. Remove emphasis markers
    result = re.sub(r"\*\*", "", result)
    result = re.sub(r"__", "", result)
    result = re.sub(r"\*", "", result)
    result = re.sub(r"_", "", result)
    result = re.sub(r"~~", "", result)

    # Clean up punctuation artifacts
    result = re.sub(r"\s{2,}", " ", result).strip()
    result = re.sub(r"\s([.,;:!?])", r"\1", result)

    return result


def segment_for_speech(text: str, max_chars: int = 240) -> list[str]:
    """Split text into speech segments at sentence boundaries."""
    if not text or text.isspace():
        return []

    # Split on sentence boundaries, preserving terminators
    sentences = re.findall(r'[^.!?।\u2026]+[.!?।\u2026]?', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    segments = []
    for s in sentences:
        # Each sentence is its own segment unless it exceeds max_chars
        if len(s) <= max_chars:
            segments.append(s)
            continue

        # If sentence exceeds max_chars, split it into words
        current_segment = []
        current_len = 0
        words = s.split()

        for word in words:
            # If word itself is longer than max_chars, split it
            if len(word) > max_chars:
                # First, add the current segment if it has content
                if current_segment:
                    segments.append(" ".join(current_segment))
                    current_segment = []
                    current_len = 0

                # Split the long token
                for i in range(0, len(word), max_chars):
                    segments.append(word[i:i+max_chars])
                continue

            # If word fits in current segment, add it
            if current_len + len(word) + (1 if current_segment else 0) <= max_chars:
                current_segment.append(word)
                current_len += len(word) + (1 if len(current_segment) > 1 else 0)
            else:
                # Start new segment
                segments.append(" ".join(current_segment))
                current_segment = [word]
                current_len = len(word)

        if current_segment:
            segments.append(" ".join(current_segment))

    return segments


class TTSManager:
    def __init__(self, config=None):
        self.config = config
        self.voices: dict[str, PiperVoice] = {}
        if config is not None and hasattr(config, "piper_dir"):
            self.voice_paths = {
                "en": os.path.join(config.piper_dir, "en_US-libritts_r-medium.onnx"),
                "hi": os.path.join(config.piper_dir, "hi_IN-rohan-medium.onnx"),
                "mr": os.path.join(config.piper_dir, "mr_IN-google-medium.onnx"),
            }
        else:
            self.voice_paths = VOICE_MAP

        # Background worker setup
        self._queue: Queue = Queue(maxsize=1)
        self._current_cancel: Optional[threading.Event] = None
        self._play_lock = threading.Lock()
        self._closed = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._start_worker()

    def _start_worker(self) -> None:
        """Start the background speech synthesis worker."""
        def worker_loop():
            while not self._closed.is_set():
                try:
                    job = self._queue.get(timeout=0.1)
                except Empty:
                    continue
                if job is None:  # Sentinel for shutdown
                    break
                segments, lang, cancel_event = job
                with self._play_lock:
                    self._current_cancel = cancel_event

                for segment in segments:
                    if self._closed.is_set() or cancel_event.is_set():
                        break
                    try:
                        data, sr = self.synthesize(segment, lang)
                    except Exception as e:
                        log.error(f"Synthesis failed: {e}")
                        continue

                    with self._play_lock:
                        # Hold the lock across the cancel check and playback start
                        # so /stop cannot interleave between them.
                        if self._closed.is_set() or cancel_event.is_set():
                            continue
                        try:
                            sd.play(data, sr)
                        except Exception as e:
                            log.error(f"Playback start failed: {e}")
                            continue

                    # Never hold the lock during wait or synthesis.
                    try:
                        sd.wait()
                    except Exception as e:
                        log.error(f"Playback wait failed: {e}")
                        try:
                            sd.stop()
                        except Exception:
                            pass
                        continue

                with self._play_lock:
                    self._current_cancel = None

        self._worker = threading.Thread(target=worker_loop, daemon=True)
        self._worker.start()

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
        """Enqueue speech for non-blocking playback. Returns immediately."""
        cleaned = clean_for_tts(text)
        segments = segment_for_speech(cleaned)

        cancel_event = threading.Event()

        # Cancel any currently playing speech
        with self._play_lock:
            if self._current_cancel is not None:
                self._current_cancel.set()

        try:
            self._queue.put_nowait((segments, lang, cancel_event))
        except:
            pass  # Queue full, drop old job and try again
            try:
                self._queue.get_nowait()
            except Empty:
                pass
            try:
                self._queue.put_nowait((segments, lang, cancel_event))
            except:
                log.warning("Failed to enqueue speech")

    def stop_current_speech(self) -> None:
        """Stop active and pending speech immediately."""
        with self._play_lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            sd.stop()
        try:
            self._queue.get_nowait()
            self._queue.task_done()
        except Empty:
            pass

    def close(self) -> None:
        """Shutdown the speech worker cleanly."""
        self._closed.set()
        with self._play_lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            sd.stop()
        try:
            self._queue.put_nowait(None)
        except Full:
            pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)


def synthesize(text: str, lang: str, piper_dir: str = PIPER_DIR) -> tuple[np.ndarray, int]:
    """Standalone synthesis function for backward compatibility."""
    tts = TTSManager(type('Config', (), {'piper_dir': piper_dir})())
    return tts.synthesize(text, lang)


TTSService = TTSManager