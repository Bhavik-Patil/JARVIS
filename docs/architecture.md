# Architecture
- config.py loads environment configuration.
- llm/ollama_client.py streams /api/chat responses.
- core/conversation.py stores bounded history.
- core/assistant.py coordinates prompt + stream.
- cli/terminal.py handles commands and errors.
