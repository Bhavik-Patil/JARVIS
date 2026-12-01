"""Tests for TTS text normalization and segmentation."""
import pytest


class TestCleanForTTS:
    """Tests for clean_for_tts() - remove Markdown formatting while preserving content."""

    def test_removes_emphasis_markers(self):
        """* and ** should be stripped but text preserved."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("This is *emphasized* and this is **bold**.")
        assert result == "This is emphasized and this is bold."

    def test_removes_inline_code_markers(self):
        """Backticks removed but identifier preserved."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("Use `sys.exit()` to quit.")
        assert result == "Use sys.exit() to quit."

    def test_removes_fenced_code_blocks(self):
        """Fenced code blocks become instruction sentence."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("```python\nprint('hello')\n```")
        assert result == "I've included a code example on screen."

    def test_removes_tilde_code_blocks(self):
        """Tilde fences handled same as backticks."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("~~~javascript\nconst x = 1;\n~~~")
        assert result == "I've included a code example on screen."

    def test_converts_links_to_labels(self):
        """Markdown links show only the descriptive text."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("See [JARVIS docs](https://example.com/jarvis) for details.")
        assert result == "See JARVIS docs for details."
        assert "https" not in result

    def test_drops_bare_urls(self):
        """Bare URLs are removed, trailing punctuation kept."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("Visit https://example.com/page?x=1 for more.")
        assert result == "Visit for more."

    def test_removes_heading_syntax(self):
        """Markdown headings stripped to text."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("# Main Title")
        assert result == "Main Title"
        result = clean_for_tts("## Subtitle ###")
        assert result == "Subtitle ###"

    def test_removes_blockquotes(self):
        """Blockquote markers stripped."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("> This is quoted text.")
        assert result == "This is quoted text."

    def test_removes_bullet_lists(self):
        """List markers stripped but content kept."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("- Item one\n- Item two")
        assert result == "Item one\nItem two"
        result = clean_for_tts("1. First\n2. Second")
        assert result == "First\nSecond"

    def test_converts_tables_to_sentences(self):
        """Markdown tables become natural sentences."""
        from jarvis.voice.tts_service import clean_for_tts
        doc = """| Name | Age |
|------|-----|
| Alice | 30 |
| Bob | 25 |"""
        result = clean_for_tts(doc)
        assert "Name" in result
        assert "Alice" in result
        assert "30" in result
        assert "Bob" in result
        assert "25" in result
        assert "|" not in result or "---" not in result

    def test_preserves_hindi_text(self):
        """Hindi characters remain intact."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("नमस्ते, आप कैसे हैं?")
        assert result == "नमस्ते, आप कैसे हैं?"

    def test_preserves_marathi_text(self):
        """Marathi characters remain intact."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("नमस्कार, तुमून कसे आहात?")
        assert "नमस्कार" in result

    def test_preserves_technical_terms(self):
        """Identifiers like C++, GPT-4, 10kHz must survive."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("Use C++17 or GPT-4 Turbo for 10 kHz audio.")
        assert "C++17" in result
        assert "GPT-4" in result
        assert "10 kHz" in result

    def test_removes_hyperlink_symbols_alone(self):
        """A lone * at word boundary is removed."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("hello * world")
        assert result == "hello world"

    def test_handles_empty_string(self):
        """Empty input returns empty output."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("")
        assert result == ""

    def test_handles_whitespace_only(self):
        """Whitespace-only returns empty."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("   \n\t  ")
        assert result == ""

    def test_preserves_images_alt_text_only(self):
        """Image alt text is kept, URL dropped."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("![Screenshot of the dashboard](https://img.com/dash.png)")
        assert result == "Screenshot of the dashboard"


class TestSegmentForSpeech:
    """Tests for segment_for_speech() - split long text into manageable chunks."""

    def test_returns_list_of_strings(self):
        """Should return a list."""
        from jarvis.voice.tts_service import segment_for_speech
        result = segment_for_speech("Hello world.")
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_splits_long_text(self):
        """Text over 240 chars should be split."""
        from jarvis.voice.tts_service import segment_for_speech
        long_text = "A. " * 400  # 1200 chars
        result = segment_for_speech(long_text)
        assert len(result) > 1

    def test_respects_max_chars(self):
        """Each segment should be <= max_chars, unless unbroken token."""
        from jarvis.voice.tts_service import segment_for_speech
        text = ("Word. " * 80)[:-1]  # ~380 chars
        result = segment_for_speech(text, max_chars=100)
        assert all(len(s) <= 100 for s in result)

    def test_splits_on_hindi_danda(self):
        """Hindi danda (।) is a sentence terminator."""
        from jarvis.voice.tts_service import segment_for_speech
        text = "पहला वाक्य। दूसरा वाक्य।"
        result = segment_for_speech(text)
        assert len(result) >= 2

    def test_splits_on_period(self):
        """Period creates separate segments."""
        from jarvis.voice.tts_service import segment_for_speech
        text = "First sentence. Second sentence."
        result = segment_for_speech(text)
        # Each sentence with its terminator is a segment
        assert result == ["First sentence.", "Second sentence."]

    def test_splits_on_question_mark(self):
        """Question mark creates separate segments."""
        from jarvis.voice.tts_service import segment_for_speech
        text = "How are you? I am fine."
        result = segment_for_speech(text)
        assert result == ["How are you?", "I am fine."]

    def test_splits_on_exclamation(self):
        """Exclamation mark creates separate segments."""
        from jarvis.voice.tts_service import segment_for_speech
        text = "Hello! Welcome to JARVIS."
        result = segment_for_speech(text)
        assert result == ["Hello!", "Welcome to JARVIS."]

    def test_handles_empty_string(self):
        """Empty input returns empty list."""
        from jarvis.voice.tts_service import segment_for_speech
        assert segment_for_speech("") == []

    def test_handles_whitespace_only(self):
        """Whitespace input returns empty list."""
        from jarvis.voice.tts_service import segment_for_speech
        assert segment_for_speech("   \n\t  ") == []