
import sys
sys.path.insert(0, 'C:/Project/JARVIS')
from src.jarvis.voice.tts_service import TTSManager

def test_speak():
    manager = TTSManager()
    languages = ["en", "hi", "mr"]

    for lang in languages:
        print(f"Testing language: {lang}")
        try:
            manager.speak("Hello", lang)
            print(f"  SUCCESS: Spoke in {lang}")
        except Exception as e:
            print(f"  FAILURE: Speak error: {e}")

if __name__ == "__main__":
    test_speak()
