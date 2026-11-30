from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator

class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def stream(self, messages: list[dict[str, str]], context_window: int) -> Iterator[str]:
        payload = json.dumps({"model": self.model, "messages": messages, "stream": True, "options": {"num_ctx": context_window}}).encode()
        req = urllib.request.Request(self.base_url + "/api/chat", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            for raw in response:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError("Malformed streamed response") from exc
                content = data.get("message", {}).get("content")
                if isinstance(content, str) and content:
                    yield content
