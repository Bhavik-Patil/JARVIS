from __future__ import annotations

import logging
import sys

from ..core.assistant import Assistant
from ..config import load_config
from ..llm.ollama_client import OllamaClient
from ..utils.logging_config import setup_logging
from ..voice.audio_manager import AudioManager
from ..voice.stt_service import STTService
from ..voice.tts_service import TTSService, TTSShutdownError
from ..voice.language_manager import LanguageManager

log = logging.getLogger("jarvis")

def main() -> None:
    setup_logging()
    try:
        config = load_config()
    except Exception as exc:
        print(f"Configuration error: {exc}")
        sys.exit(2)
    client = OllamaClient(config.ollama_base_url, config.model_name, config.request_timeout)
    assistant = Assistant(client, config)

    audio_mgr = AudioManager(config.sample_rate, config.max_record_seconds)
    stt = STTService(config)
    tts = TTSService(config)
    lang_mgr = LanguageManager(config.default_language, voice_enabled=config.voice_enabled)

    print(f"JARVIS ready (Voice {'Enabled' if lang_mgr.voice_enabled else 'Disabled'}). Type /help for commands.")
    try:
        while True:
            try:
                user_input = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nShutting down JARVIS.")
                break
            if not user_input:
                continue
            if user_input == "/exit":
                print("JARVIS shutting down.")
                break
            if user_input == "/stop":
                tts.stop_current_speech()
                print("Speech stopped.")
                continue
            if user_input.startswith("/listen"):
                print("Recording... (press Ctrl+C to stop)")
                try:
                    audio_data = audio_mgr.record()
                    if lang_mgr.auto_detect:
                        text, detected = stt.transcribe(audio_data, language=None)
                        lang_mgr.current = detected
                        print(f"Detected language: {detected}")
                    else:
                        text, _ = stt.transcribe(audio_data, language=lang_mgr.current_language)
                    print(f"Recognized: {text}")
                    user_input = text
                except KeyboardInterrupt:
                    print("\nRecording cancelled.")
                    continue
            elif user_input.startswith("/voice"):
                parts = user_input.split()
                if len(parts) > 1:
                    lang_mgr.set_voice_enabled(parts[1] == "on")
                    print(f"Voice enabled: {lang_mgr.voice_enabled}")
                else:
                    print("Usage: /voice on|off")
                continue
            elif user_input.startswith("/language"):
                parts = user_input.split()
                if len(parts) > 1:
                    lang_mgr.set_language(parts[1])
                    print(f"Language set to: {lang_mgr.current_language}")
                continue
            elif user_input == "/clear":
                print("Screen cleared.")
                continue
            elif user_input == "/reset":
                assistant.reset()
                print("Conversation reset.")
                continue
            elif user_input == "/status":
                print(f"Model: {config.model_name} | Voice: {lang_mgr.voice_enabled} | Language: {lang_mgr.current_language}")
                continue
            elif user_input == "/help":
                print("/help  /clear  /reset  /status  /exit  /listen  /stop  /voice [on/off]  /language [auto/en/hi/mr]")
                continue

            print("JARVIS: ", end="", flush=True)
            try:
                response_text = ""
                for chunk in assistant.ask(user_input):
                    print(chunk, end="", flush=True)
                    response_text += chunk
                print()
                if lang_mgr.voice_enabled:
                    try:
                        tts.speak(response_text, lang_mgr.current_language)
                    except Exception as exc:
                        log.error(f"TTS failure: {exc}")
                        print(f"\nTTS Error: {exc}")
            except Exception as exc:
                log.exception("Request failed")
                print(f"\nError: {exc}")
    finally:
        try:
            tts.close()
        except TTSShutdownError as exc:
            log.error(f"TTS shutdown incomplete: {exc}")
        finally:
            stt.cleanup()

log.info("JARVIS started")
if __name__ == "__main__":
    main()