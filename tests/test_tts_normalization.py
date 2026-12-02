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
        """# markdown headings removed."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("# Hello World\n## Subheader\nSome text.")
        assert "#" not in result
        assert "Hello World" in result
        assert "Subheader" in result

    def test_removes_blockquotes(self):
        """> blockquotes become paragraphs."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("> This is quoted text.\n> Multiple lines.")
        assert ">" not in result
        assert "This is quoted text" in result

    def test_removes_bullet_lists(self):
        """Dash bullets removed and line breaks preserved."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("- Item 1\n- Item 2")
        assert result == "Item 1\nItem 2"

    def test_converts_tables_to_sentences(self):
        """Tables become sentences."""
        from jarvis.voice.tts_service import clean_for_tts
        input_text = """| Name | Age |
|------|-----|
| Alice | 30 |
| Bob | 25 |"""
        result = clean_for_tts(input_text)
        assert "Name" in result
        assert "Alice" in result
        assert "Bob" in result

    def test_preserves_hindi_text(self):
        """Hindi characters preserved through markdown stripping."""
        from jarvis.voice.tts_service import clean_for_tts
        result = clean_for_tts("नमस्ते *भिम* और **आपका स्वागत** है।")
        assert "नमस्ते" in result
        assert "भिम" in result
        assert "आपका स्वागत" in result


class TestSegmentForSpeech:
    """Tests for segment_for_speech() - split text into speech segments."""

    def test_splits_long_sentence_with_period(self):
        """Long sentences exceeding max_chars must be split at word boundaries."""
        from jarvis.voice.tts_service import segment_for_speech

        text = ("This is a very long sentence that should definitely be longer than "
                "two hundred and forty characters because it just keeps going on and on "
                "and on and on and on and on and on and on and on and on and on and on "
                "and on and on and on and on and on and on and on and on and on and on "
                "and on and on and on.")

        segments = segment_for_speech(text, max_chars=240)

        # Must produce multiple segments
        assert len(segments) > 1

        # Each segment must be within limit
        for s in segments:
            assert len(s) > 0, "Segments must be nonempty"
            assert len(s) <= 240, f"Segment exceeds max: {len(s)} chars"

        # All words must be preserved
        words = text.split()
        preserved_words = " ".join(segments).split()
        for word in words:
            assert word in preserved_words, f"Word lost: {word}"

    def test_max_segment_length_respected(self):
        """Assert each segment is at most 240 characters, except unbroken tokens."""
        from jarvis.voice.tts_service import segment_for_speech

        # Text with no spaces - should be split even if breaking tokens
        long_token = "a" * 300
        segments = segment_for_speech(long_token, max_chars=240)

        # Should split the unbroken token
        assert all(len(s) <= 240 for s in segments)
        # All original chars preserved
        assert "".join(segments) == long_token

    def test_preserves_all_punctuation_and_special_chars(self):
        """Verify punctuation and special characters survive normalization."""
        from jarvis.voice.tts_service import segment_for_speech, clean_for_tts

        # Test clean_for_tts preserves
        input_text = "Hello! How are you? Fine. Let's go... right?"
        result = clean_for_tts(input_text)
        assert "Hello!" in result
        assert "How are you?" in result

        # Test segment_for_speech preserves
        segments = segment_for_speech(input_text)
        joined = " ".join(segments)
        assert "Hello!" in joined
        assert "How are you?" in joined

    def test_empty_input_returns_empty_list(self):
        """Empty or whitespace input returns empty list."""
        from jarvis.voice.tts_service import segment_for_speech

        assert segment_for_speech("") == []
        assert segment_for_speech("   ") == []
        assert segment_for_speech("\n\t") == []

    def test_short_sentences_preserved(self):
        """Short sentences should remain as single segments."""
        from jarvis.voice.tts_service import segment_for_speech

        text = "Hello. How are you? I'm fine."
        segments = segment_for_speech(text)

        assert len(segments) == 3
        assert "Hello" in segments[0]
        assert "How are you" in segments[1]
        assert "I'm fine" in segments[2]

    def test_sentence_boundaries_preserved(self):
        """Sentence terminators should be preserved."""
        from jarvis.voice.tts_service import segment_for_speech

        text = "First sentence. Second sentence!"
        segments = segment_for_speech(text)

        combined = "".join(segments)
        assert "First sentence." in combined
        assert "Second sentence!" in combined