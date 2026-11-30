from jarvis.config import Config

def test_defaults():
    c = Config()
    assert c.model_name == "qwen3.5:4b"
    assert c.context_window == 8192

def test_invalid_timeout():
    c = Config(request_timeout=0)
    try:
        c.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
