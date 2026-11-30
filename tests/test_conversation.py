from jarvis.core.conversation import Conversation

def test_history_and_trim():
    c = Conversation()
    for i in range(5): c.add_user(str(i))
    c.trim(3)
    assert len(c.messages) == 3
    c.reset()
    assert c.messages == []
