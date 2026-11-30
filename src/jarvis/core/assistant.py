from __future__ import annotations

from collections.abc import Iterator

from .conversation import Conversation
from .personality import SYSTEM_PROMPT
from ..llm.ollama_client import OllamaClient

class Assistant:
    def __init__(self, client: OllamaClient, config):
        self.client = client
        self.config = config
        self.conversation = Conversation()

    def ask(self, prompt: str) -> Iterator[str]:
        self.conversation.add_user(prompt)
        self.conversation.trim(self.config.max_history)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.conversation.messages]
        chunks: list[str] = []
        for chunk in self.client.stream(messages, self.config.context_window):
            chunks.append(chunk)
            yield chunk
        self.conversation.add_assistant("".join(chunks))

    def reset(self) -> None:
        self.conversation.reset()
