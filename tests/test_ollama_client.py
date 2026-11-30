import json
from jarvis.llm.ollama_client import OllamaClient

def test_stream_parses(monkeypatch):
    class Resp:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self):
            yield b'{"message":{"content":"hi"}}\n'
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Resp())
    c = OllamaClient("http://localhost", "m", 1)
    assert list(c.stream([], 8192)) == ["hi"]
