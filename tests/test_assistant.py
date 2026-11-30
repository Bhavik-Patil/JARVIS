from jarvis.core.assistant import Assistant
from jarvis.config import Config

class FakeClient:
    def stream(self, messages, context_window):
        yield "a"; yield "b"

def test_assistant_flow():
    a = Assistant(FakeClient(), Config())
    assert "".join(a.ask("hello")) == "ab"
    assert a.conversation.messages[-1]["role"] == "assistant"
