from __future__ import annotations

from dataclasses import dataclass, field

@dataclass
class Conversation:
    messages: list[dict[str, str]] = field(default_factory=list)

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def reset(self) -> None:
        self.messages.clear()

    def trim(self, max_messages: int) -> None:
        while len(self.messages) > max_messages:
            self.messages.pop(0)
